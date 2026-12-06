"""Check native overlay arithmetic, gradient propagation and decode-window invariance."""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from strata_kernels.qwen4_loop_cuda import refine_native
from strata_kernels.qwen4_overlay import LoopOverlay
from strata_kernels.qwen4_sequence import refine_streams


def check(device, dtype, rank):
    overlay = LoopOverlay("0" * 64, rank=rank, device=device, dtype=dtype)
    a, b = (torch.randn(5, 4, 2048, device=device, requires_grad=True) for _ in range(2))
    with torch.no_grad():
        overlay.exit_gate[0].uniform_(-0.7, 0.7)
        overlay.step[0].normal_()
    params = [p[0] for p in (overlay.down, overlay.up, overlay.step, overlay.exit_gate)]
    native = refine_native(a, b, *params)
    reference = refine_streams(a, b, *params)
    error = float((native.detach() - reference.detach()).norm() / reference.detach().norm())
    assert error < (0.005 if dtype == torch.bfloat16 else 1e-6), error
    upstream = torch.randn_like(native)
    left = torch.autograd.grad(native, (a, b, *params), upstream)
    right = torch.autograd.grad(reference, (a, b, *params), upstream)
    for x, y in zip(left, right):
        torch.testing.assert_close(x, y, rtol=0, atol=0)
        assert torch.isfinite(x).all() and x.norm() > 0
    with torch.no_grad():
        single = torch.cat([refine_native(a[i:i+1], b[i:i+1], *params) for i in range(len(a))])
        assert torch.equal(single, native)
        assert torch.equal(refine_native(a, b, *params[:-1], torch.zeros_like(params[-1])), a)
    print(device, dtype, rank, "relative L2", error, flush=True)


if __name__ == "__main__":
    if torch.cuda.device_count() == 0:
        raise SystemExit("this check requires a CUDA device")
    torch.manual_seed(1442)
    for device_id in range(torch.cuda.device_count()):
        for dtype in (torch.float32, torch.bfloat16):
            for rank in (16, 32):
                check(torch.device("cuda", device_id), dtype, rank)
