"""Check native K3 values and its BF16 straight-through head Jacobian on stock states."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from strata_kernels.basalt_head import native_logit_tiles
from strata_kernels.basalt_loader import BasaltExperts, load_basalt_head
from strata_kernels.loss import fused_lm_head_loss


def check(pack, fixture, capture):
    if pack.sha256() != fixture["base_sha256"]:
        raise ValueError("stock rows belong to another pack")
    rows = fixture["rows"]
    device = torch.device("cuda", 0)
    h = torch.from_numpy(np.fromfile(capture, "<f4").reshape(len(rows), 2048)).to(device)
    h.requires_grad_()
    view = pack.weight("output.weight")
    w = load_basalt_head(pack, device)
    y = torch.tensor([r["target"] for r in rows], device=device)
    expected = torch.tensor([r["logprob"] for r in rows], device=device)
    logp, _ = fused_lm_head_loss(
        h, w, y, native_head=view, return_token_logprobs=True, deterministic=True
    )
    drift = (logp.detach() - expected).abs().max().item()
    assert drift <= 0.0001, drift

    # Position zero has an anchor and a weighted policy gradient. Position one
    # has an anchor only. All later positions must have exactly zero gradient.
    pos = torch.arange(2, device=device)
    ids = torch.tensor([r["top_ids"] for r in rows[:2]], device=device)
    lq = torch.tensor([r["top_logprobs"] for r in rows[:2]], device=device)
    lp = lq.roll(1, dims=1)
    labels = y.clone()
    labels[1:] = -100
    logp, _, kl = fused_lm_head_loss(
        h, w, labels, native_head=view, return_token_logprobs=True, deterministic=True,
        anchor=(pos, ids, lp),
    )
    expected_kl = (lp.exp() * (lp - lq)).sum()
    torch.testing.assert_close(kl, expected_kl, atol=5e-6, rtol=1e-5)
    assert logp[1:].count_nonzero() == 0
    coeff = 0.7
    (-coeff * logp[0] + kl).backward()
    with torch.no_grad():
        # Permuting top-16 probabilities preserves the "other" bucket. Its
        # derivative cancels, leaving only the 16 known weight rows for KL.
        ref = torch.einsum("nk,nkh->nh", (lq.double().exp() - lp.double().exp()), w[ids].double())
        mean_weight = torch.zeros(2048, device=device, dtype=torch.float64)
        for start, tile in native_logit_tiles(view, h[:1], 2048):
            prob = (tile[0].double() - rows[0]["logsumexp"]).exp()
            mean_weight += prob @ w[start : start + len(prob)].double()
        ref[0] += coeff * (mean_weight - w[y[0]].double())
        assert h.grad[2:].count_nonzero() == 0
        err = (h.grad[:2].double() - ref).norm(dim=1) / ref.norm(dim=1)
        assert torch.isfinite(h.grad).all() and (err < 0.01).all(), err
    print("max target drift", drift, "anchor KL", kl.item(), "gradient relative L2", err.tolist(),
          "gradient norms", h.grad[:2].norm(dim=1).tolist(), "peak reserved", torch.cuda.max_memory_reserved())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pack", type=Path, required=True)
    parser.add_argument("--stock", type=Path, required=True)
    parser.add_argument("--hidden-f32", type=Path, required=True)
    args = parser.parse_args()
    with BasaltExperts.open(args.pack) as pack:
        check(pack, json.loads(args.stock.read_text()), args.hidden_f32)
