"""Collect real Qwen4 MoE inputs and post-SiLU activations one CPU layer at a time."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from types import MethodType

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer
from torch import nn
from torch.nn import functional as F
from transformers.models.qwen4_exp.modeling_qwen4_exp import (
    Qwen4ExpTextConfig,
    Qwen4ExpTextDecoderLayer,
    Qwen4ExpTextRotaryEmbedding,
)

PREFIX = "model.language_model."


class Source:
    def __init__(self, path):
        self.path = path
        self.index = json.loads((path / "model.safetensors.index.json").read_text())[
            "weight_map"
        ]

    def tensor(self, key):
        with safe_open(self.path / self.index[key], framework="pt", device="cpu") as f:
            return f.get_tensor(key)


class ShardedEmbedding(nn.Module):
    def __init__(self, source, prefix):
        super().__init__()
        self.tables = [source.tensor(prefix + f".shard_{i}.weight") for i in range(128)]
        self.weight = self.tables[0]  # Transformers uses weight.device for placement.

    def forward(self, indices):
        rows, cols = self.weight.shape
        flat = indices.flatten()
        result = torch.empty(len(flat), cols, dtype=self.weight.dtype)
        shard_ids = flat // rows
        for shard in shard_ids.unique().tolist():
            select = shard_ids == shard
            result[select] = self.tables[shard][flat[select] % rows]
        return result.view(*indices.shape, cols).float()


def prepare_layer(source, config, index):
    prefix = PREFIX + f"layers.{index}."
    with torch.device("meta"):
        layer = Qwen4ExpTextDecoderLayer(config, index)
    state = {}
    for key in layer.state_dict():
        if key == "ple.ple_embedding.ngram_embedding.weight":
            continue
        weight = source.tensor(prefix + key)
        state[key] = (
            weight
            if ".experts." in key or not weight.is_floating_point()
            else weight.float()
        )
    if layer.ple is not None:
        layer.ple.ple_embedding.ngram_embedding = ShardedEmbedding(
            source, prefix + "ple.ple_embedding.ngram_embedding"
        )
    layer.load_state_dict(state, strict=True, assign=True)
    return layer.eval()


def gram_blocks(values):
    groups = (
        values.reshape(-1, values.shape[-1] // 128, 128).transpose(0, 1).contiguous()
    )
    return groups.transpose(1, 2) @ groups


def upper_factor(gram):
    h = gram.double()
    diag = h.diagonal(dim1=-2, dim2=-1)
    diag.add_(0.01 * diag.mean(-1, keepdim=True).clamp_min(1e-20))
    inv = torch.cholesky_inverse(torch.linalg.cholesky(h))
    return torch.linalg.cholesky(inv, upper=True).float().contiguous()


def track_experts(layer, stats):
    # This is the Transformers eager expert forward with the two real GPTQ inputs captured.
    def forward(self, hidden, selected, weights):
        stats["gate_up_proj"] = gram_blocks(hidden)
        output = torch.zeros_like(hidden)
        activities = []
        for expert in selected.unique().tolist():
            tokens, ranks = torch.where(selected == expert)
            gate, up = F.linear(
                hidden[tokens], self.gate_up_proj[expert].float()
            ).chunk(2, dim=-1)
            intermediate = self.act_fn(gate) * up
            activities.append(intermediate)
            result = F.linear(intermediate, self.down_proj[expert].float())
            output.index_add_(0, tokens, result * weights[tokens, ranks, None])
        stats["down_proj"] = gram_blocks(torch.cat(activities))
        stats["expert_hits"] = selected.flatten().bincount(minlength=self.num_experts)
        return output

    layer.mlp.experts.forward = MethodType(forward, layer.mlp.experts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("documents", nargs="+", type=Path)
    parser.add_argument("--tokens", type=int, default=128)
    parser.add_argument("--threads", type=int, default=12)
    parser.add_argument("--layers", type=int, default=40)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    source = Source(args.source)
    cfg = json.loads((args.source / "config.json").read_text())["text_config"]
    config = Qwen4ExpTextConfig.from_dict(cfg)
    config._attn_implementation = "eager"
    tokenizer = Tokenizer.from_file(
        str(args.source / "tokenizer-compat/tokenizer.json")
    )
    docs = [
        tokenizer.encode(file.read_text(), add_special_tokens=False).ids
        for file in args.documents
    ]
    # Select two disjoint, equal-length contiguous excerpts from each document.
    if any(len(doc) < 2 * args.tokens for doc in docs):
        raise ValueError("each calibration document must contain two full excerpts")
    ids = torch.tensor(
        [
            doc[offset : offset + args.tokens]
            for doc in docs
            for offset in (0, len(doc) // 2)
        ]
    )
    args.output.mkdir(parents=True, exist_ok=True)
    identity = {
        "token_sha256": hashlib.sha256(ids.numpy().tobytes()).hexdigest(),
        "tokens": ids.numel(),
        "sequence_length": args.tokens,
        "documents": [p.name for p in args.documents],
        "source": (args.source / "GAMPO_SOURCE_REVISION").read_text().strip(),
        "program_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    manifest = args.output / "calibration.json"
    if manifest.exists() and json.loads(manifest.read_text()) != identity:
        raise ValueError("calibration inputs differ from this output directory")
    manifest.write_text(json.dumps(identity, indent=2))
    hidden = source.tensor(PREFIX + "embed_tokens.weight")[ids].float()
    positions = torch.arange(args.tokens).view(1, 1, -1).expand(3, len(ids), -1)
    rope = Qwen4ExpTextRotaryEmbedding(config)(hidden, positions)
    mask = torch.full((args.tokens, args.tokens), torch.finfo(hidden.dtype).min).triu(
        1
    )[None, None]
    hidden = hidden.repeat(1, 1, config.hc_count)
    for index in range(args.layers):
        out = args.output / f"calibration-{index:02}.safetensors"
        if out.exists():
            hidden = load_file(out)["hidden_out"]
            continue
        layer = prepare_layer(source, config, index)
        stats = {}
        track_experts(layer, stats)
        hidden = layer(
            hidden,
            position_embeddings=rope,
            attention_mask=mask.expand(len(ids), -1, -1, -1),
            ple_input_ids=ids,
        )
        if not hidden.isfinite().all():
            raise ValueError(f"nonfinite hidden state in layer {index}")
        for name in ("gate_up_proj", "down_proj"):
            stats[name] = upper_factor(stats[name])
        stats["hidden_out"] = hidden.contiguous()
        temporary = out.with_suffix(".partial")
        save_file(stats, temporary)
        os.replace(temporary, out)
        print(
            f"calibrated layer {index} with {int((stats['expert_hits'] > 0).sum())}/256 experts routed",
            flush=True,
        )
        del layer


if __name__ == "__main__":
    with torch.inference_mode():
        main()
