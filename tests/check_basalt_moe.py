"""Real Qwen4 layer-0 frozen MoE forward and analytical backward parity."""
import argparse
from pathlib import Path
import sys
import tempfile

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from strata_kernels.basalt_loader import BasaltExperts
from strata_kernels.moe import fused_moe_experts, pack_basalt_experts
from check_basalt_tile import build_reference, reference_bits


def check(pack, decode, deterministic):
    weights = pack_basalt_experts(pack, 0, "cuda")
    # Two documents use disjoint rows, share experts, and hit both ends of the real expert array.
    ids = torch.tensor([[0, 2, 31, 63, 64, 127, 128, 255],
                        [255, 128, 127, 64, 63, 31, 2, 0],
                        [2, 0, 31, 63, 64, 127, 255, 128]], dtype=torch.int32)
    flat = ids.flatten()
    order = flat.argsort(stable=True).int().cuda()
    counts = flat.bincount(minlength=pack.experts)
    offsets = counts.cumsum(0) - counts
    active = counts.nonzero().flatten()
    tiles = torch.stack((active, offsets[active], counts[active]), dim=1).int().cuda()
    torch.manual_seed(843)
    x = torch.randn(len(ids), pack.hidden, dtype=torch.bfloat16, device="cuda", requires_grad=True)
    w = torch.rand(ids.shape, device="cuda").softmax(-1).requires_grad_()
    dy = torch.randn_like(x)
    dy[-1].zero_()  # No contribution from the second document.
    xr = x.detach().double().requires_grad_()
    wr = w.detach().double().requires_grad_()
    yr = torch.zeros_like(xr)
    for expert in active.tolist():
        tok, slot = torch.where(ids == expert)
        matrix = {}
        for role in ("gate", "up", "down"):
            proj = pack.projection(0, expert, role)
            bits = reference_bits(decode, proj.blocks, proj.scale)
            matrix[role] = torch.from_numpy(bits.view(np.int16)).view(torch.bfloat16).cuda().double().reshape(proj.blocks.shape[0], -1)
        h = F.silu(xr[tok] @ matrix["gate"].T) * (xr[tok] @ matrix["up"].T)
        yr = yr.index_add(0, tok.cuda(), (h @ matrix["down"].T) * wr[tok, slot, None])
    dxr, dwr = torch.autograd.grad(yr, (xr, wr), grad_outputs=dy.double())

    def fused():
        y = fused_moe_experts(x, w, order, tiles, weights, deterministic=deterministic)
        return y, *torch.autograd.grad(y, (x, w), grad_outputs=dy)

    observed = fused()
    if deterministic and not all(torch.equal(a, b) for a, b in zip(observed, fused())):
        raise AssertionError("K1 deterministic repeat changed bits")
    if observed[1][-1].count_nonzero() or observed[2][-1].count_nonzero():
        raise AssertionError("cross-document K1 gradient")
    for name, actual, ref in zip(("y", "dx", "dw"), observed, (yr, dxr, dwr)):
        # BF16 rounding occurs at the kernel's intermediate activation and gradient boundaries.
        delta = actual.double() - ref
        rel = (delta.norm() / ref.norm()).item()
        print(f"det={deterministic} {name}: relative L2={rel:.8g} max_abs={delta.abs().max().item():.8g}")
        if not 0 <= rel <= 0.012:
            raise AssertionError(f"K1 {name} exceeds 0.012 relative L2")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pack", type=Path, required=True)
    parser.add_argument("--basalt-source", type=Path, required=True)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp, BasaltExperts.open(args.pack) as pack:
        oracle = build_reference(args.basalt_source, tmp)
        for deterministic in (True, False):
            check(pack, oracle, deterministic)
    print("peak allocated/reserved", torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved())
