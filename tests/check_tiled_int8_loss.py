"""Compare exact integer head GEMM with FP64 on a real supervised coding document."""

import argparse
import json
from pathlib import Path
import sys
import time

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from strata_kernels import basalt_head, loss
from strata_kernels.basalt_forward import native_sweep
from strata_kernels.basalt_loader import BasaltExperts, load_basalt_head
from strata_kernels.basalt_pin import file_sha256
from strata_kernels.qwen4_rollouts import pack_tokenizer
from strata_kernels.qwen4_training import sft_examples


def reference_head(view, hidden, v_tile):
    assert view.storage == "head_i8"
    h = hidden.float()
    scale = h.abs().amax(-1, keepdim=True) / 127
    activ = (h * torch.where(scale > 0, scale.reciprocal(), 0)).round().clamp(-127, 127)
    for col in range(0, len(view.data), v_tile):
        slab = slice(col, col + v_tile)
        weight = torch.from_numpy(view.data[slab].copy()).to(h.device, torch.float64)
        row_scale = torch.from_numpy(view.scales[slab].copy()).to(h.device)
        yield col, (activ.double() @ weight.T).float() * scale * row_scale


def bits(tensor):
    return tensor.detach().cpu().reshape(-1).contiguous().view(torch.uint8)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", required=True)
    for key in ("sft", "pack", "engine", "expert-profile", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    with BasaltExperts.open(args.pack) as pack:
        digest = pack.sha256()
        if digest != "bf3508be2b110236fe6142182821ef774a7dce3fa18f0c5dc94cd7c49d2531fb":
            raise ValueError("expected the immutable official pack")
        tokenizer = pack_tokenizer(pack, args.expert_profile.parents[2])
        ids, labels = next(sft_examples(args.sft, tokenizer, 2048))
        _, hidden = native_sweep(pack, args.engine, args.expert_profile, args.profile, ids)
        hidden = hidden.contiguous().to("cuda:0")
        labels = torch.tensor(labels, device=hidden.device)
        positions = (labels >= 0).nonzero().flatten()
        w = load_basalt_head(pack, hidden.device)
        weights = pack.weight("output.weight")
        result = dict(base_sha256=digest, engine_sha256=file_sha256(args.engine), profile=args.profile,
                      context=len(ids), supervised=len(positions), runs=[])
        optimized = basalt_head.native_logit_tiles
        baseline = None
        try:
            for name, op in (("fp64", reference_head), ("int8", optimized), ("fp64-repeat", reference_head)):
                basalt_head.native_logit_tiles = op
                loss.native_logit_tiles = op
                start = time.monotonic()
                _, ids_top, logps = basalt_head.native_anchor(pack, hidden, positions)
                h = hidden.detach().requires_grad_()
                logp, _, kl = loss.fused_lm_head_loss(
                    h, w, labels, native_head=weights, return_token_logprobs=True, deterministic=True,
                    anchor=(positions, ids_top, logps.roll(1, dims=1)),
                )
                objective = -logp[positions].mean() + 0.05 * kl / len(positions)
                objective.backward()
                tensors = dict(anchor_ids=bits(ids_top), anchor_logprobs=bits(logps),
                               logprobs=bits(logp), kl=bits(kl), objective=bits(objective), gradient=bits(h.grad))
                elapsed = time.monotonic() - start
                if baseline is None:
                    baseline = tensors
                exact = {key: torch.equal(val, baseline[key]) for key, val in tensors.items()}
                result["runs"].append(dict(mode=name, seconds=elapsed, exact=exact,
                                           loss=objective.item(), anchor_kl=kl.item(), grad_norm=h.grad.norm().item()))
                args.output.write_text(json.dumps(result, indent=2) + "\n")
                if not all(exact.values()) or not torch.isfinite(h.grad).all() or h.grad.norm().item() == 0:
                    raise AssertionError("K3 outputs or hidden-state gradient differ from the original FP64 head")
        finally:
            basalt_head.native_logit_tiles = optimized
            loss.native_logit_tiles = optimized


if __name__ == "__main__":
    main()
