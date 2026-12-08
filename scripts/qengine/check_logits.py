"""Compare held-out next-token distributions with the original Unbound BF16 weights.

Both lanes use eager FP32 compute on CPU. The candidate lane consumes the actual
serialized routed experts. This isolates the additional error from INT6.
"""

import argparse
import json
from pathlib import Path
from types import MethodType

import torch
from calibrate import PREFIX, Source, prepare_layer
from safetensors import safe_open
from tokenizers import Tokenizer
from torch.nn import functional as F
from transformers.models.qwen4_exp.modeling_qwen4_exp import (
    Qwen4ExpTextConfig,
    Qwen4ExpTextGatedResidual,
    Qwen4ExpTextRotaryEmbedding,
)

PASSAGES = (
    "The overnight ferry reached the island before sunrise. A shopkeeper unlocked the blue door and carried two baskets of fresh bread onto the quay. Three cyclists waiting near the clock bought breakfast and asked when the road to the lighthouse would reopen.",
    "A library has one hundred and twenty books on its mathematics shelf. Thirty students each borrow two different books. If twelve of those books are returned before lunch, how many books are now available on the shelf? Show the subtraction and addition separately.",
    "To parse a comma-separated table in Python, open the input file with newline handling enabled and pass the file object to the standard library reader. Quoted fields may contain commas or embedded newlines, so splitting each line by hand can change the data.",
    "A weather station records temperature and wind speed every ten minutes. When a sensor disconnects, the database stores a missing value. Calculate the daily average using the number of valid observations, and report how many readings were missing.",
    "El tren llegó temprano a la estación. Una viajera dejó su maleta junto a la ventana y abrió la carta de su hermana. En el sobre había un mapa pequeño con una marca roja cerca del puente de piedra.",
    "A spreadsheet contains the columns date, account, description, and amount. Return a JSON object with the first and last dates and the total amount for each account. Preserve negative values for refunds and sort the account names alphabetically.",
)


def eager_experts(layer, packed, prefix):
    def forward(self, hidden, selected, weights):
        result = torch.zeros_like(hidden)
        for expert in selected.unique().tolist():
            tokens, ranks = torch.where(selected == expert)
            if packed:
                gu, down = [
                    unpack(packed, prefix + name, expert)
                    for name in ("gate_up_proj", "down_proj")
                ]
            else:
                gu, down = (
                    self.gate_up_proj[expert].float(),
                    self.down_proj[expert].float(),
                )
            gate, up = F.linear(hidden[tokens], gu).chunk(2, dim=-1)
            activation = self.act_fn(gate) * up
            result.index_add_(
                0, tokens, F.linear(activation, down) * weights[tokens, ranks, None]
            )
        return result

    layer.mlp.experts.forward = MethodType(forward, layer.mlp.experts)


def unpack(data, name, expert):
    low = data.get_slice(name + ".weight_packed")[expert, :, :]
    high = data.get_slice(name + ".weight_hi")[expert, :, :]
    scale = data.get_slice(name + ".weight_scale")[expert, :, :].float()
    lower = (
        (low.unsqueeze(-1) >> (4 * torch.arange(8, dtype=torch.int32))) & 15
    ).flatten(1)
    higher = (
        (high.unsqueeze(-1) >> (2 * torch.arange(16, dtype=torch.int32))) & 3
    ).flatten(1)
    return (
        ((lower + 16 * higher - 32).view(*scale.shape, 128)) * scale.unsqueeze(-1)
    ).flatten(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "candidate", "receipt"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--threads", type=int, default=12)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    source = Source(args.source)
    cfg = Qwen4ExpTextConfig.from_dict(
        json.loads((args.source / "config.json").read_text())["text_config"]
    )
    cfg._attn_implementation = "eager"
    tok = Tokenizer.from_file(str(args.source / "tokenizer-compat/tokenizer.json"))
    encoded = [tok.encode(p, add_special_tokens=False).ids for p in PASSAGES]
    length = min(map(len, encoded)) - 1
    ids = torch.tensor([row[:length] for row in encoded])
    truth = torch.tensor([row[1 : length + 1] for row in encoded])
    hidden = (
        source.tensor(PREFIX + "embed_tokens.weight")[ids]
        .float()
        .repeat(1, 1, cfg.hc_count)
    )
    alt = hidden.clone()
    rope = Qwen4ExpTextRotaryEmbedding(cfg)(
        hidden, torch.arange(length).view(1, 1, -1).expand(3, len(ids), -1)
    )
    mask = (
        torch.full((length, length), torch.finfo(hidden.dtype).min)
        .triu(1)[None, None]
        .expand(len(ids), -1, -1, -1)
    )
    for i in range(cfg.num_hidden_layers):
        layer = prepare_layer(source, cfg, i)
        prefix = PREFIX + f"layers.{i}.mlp.experts."
        eager_experts(layer, None, prefix)
        hidden = layer(
            hidden, position_embeddings=rope, attention_mask=mask, ple_input_ids=ids
        )
        with safe_open(
            args.candidate / f"experts-{i:02}.safetensors", framework="pt"
        ) as packed:
            eager_experts(layer, packed, prefix)
            alt = layer(
                alt, position_embeddings=rope, attention_mask=mask, ple_input_ids=ids
            )
        cosine = F.cosine_similarity(
            hidden.flatten().double(), alt.flatten().double(), dim=0
        )
        print(
            f"compared layer {i}, hidden cosine {cosine.item():.6f}",
            flush=True,
        )
        del layer
    mixer = Qwen4ExpTextGatedResidual(cfg, use_combine=False)
    mixer.load_state_dict(
        {
            k: source.tensor(PREFIX + "hyper_connection_mixer." + k).float()
            for k in mixer.state_dict()
        }
    )
    a, b = mixer(hidden).flatten(0, 1), mixer(alt).flatten(0, 1)
    head = source.tensor("lm_head.weight").float()
    total_kl, total_delta, same = 0.0, 0.0, 0
    # Only eight positions' distributions at a time.
    for i in range(0, len(a), 8):
        ref = F.log_softmax(F.linear(a[i : i + 8], head), dim=-1)
        got = F.log_softmax(F.linear(b[i : i + 8], head), dim=-1)
        total_kl += (ref.exp() * (ref - got)).sum().item()
        total_delta += (
            (ref - got).gather(1, truth.flatten()[i : i + 8, None]).sum().item()
        )
        same += (ref.argmax(1) == got.argmax(1)).sum().item()
    kl, delta = total_kl / len(a), total_delta / len(a)
    receipt = {
        "source": (args.source / "GAMPO_SOURCE_REVISION").read_text().strip(),
        "passages": len(ids),
        "next_token_positions": len(a),
        "kl_nats": kl,
        "mean_true_token_nll_change_nats": delta,
        "top1_agreement": same / len(a),
        "thresholds": {"max_kl_nats": 0.15, "max_nll_increase_nats": 0.15},
        "passed": 0 <= kl <= 0.15 and delta <= 0.15,
    }
    args.receipt.write_text(json.dumps(receipt, indent=2))
    print(json.dumps(receipt), flush=True)
    if not receipt["passed"]:
        raise SystemExit("held-out distribution check failed")


if __name__ == "__main__":
    with torch.inference_mode():
        main()
