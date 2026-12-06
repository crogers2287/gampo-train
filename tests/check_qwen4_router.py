"""Compare K2 routing, stable K1 worklists, and router derivatives on Blackwell."""
from pathlib import Path
import sys
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from strata_kernels.routing import qwen4_route_and_pack


def check(logits):
    logits.requires_grad_()
    ids, w, counts, offsets, perm, inverse, tiles = qwen4_route_and_pack(logits)
    ref = logits.detach().double().requires_grad_()
    ref_ids = ref.argsort(dim=1, descending=True, stable=True)[:, :8]
    ref_w = ref.gather(1, ref_ids).softmax(dim=1)
    torch.testing.assert_close(ids.long(), ref_ids, rtol=0, atol=0)
    torch.testing.assert_close(w.double(), ref_w, rtol=1e-6, atol=2e-7)
    grad = torch.randn_like(w)
    dx, = torch.autograd.grad(w, logits, grad)
    dxr, = torch.autograd.grad(ref_w, ref, grad.double())
    torch.testing.assert_close(dx.double(), dxr, rtol=1e-5, atol=3e-7)
    rperm = ref_ids.flatten().argsort(stable=True)
    assert torch.equal(perm.long(), rperm)
    assert torch.equal(perm[inverse.long()], torch.arange(perm.numel(), device=logits.device))
    c = torch.bincount(ref_ids.flatten(), minlength=256)
    assert torch.equal(counts, c) and torch.equal(offsets[1:], c.cumsum(0))
    expected = [(e, start, min(64, hi - start)) for e, (lo, hi) in
                enumerate(zip(offsets.tolist(), offsets[1:].tolist())) for start in range(lo, hi, 64)]
    assert tiles[tiles[:, 0] >= 0].tolist() == [list(t) for t in expected]
    return dx


if __name__ == "__main__":
    torch.manual_seed(75)
    check(torch.empty(0, 256, device="cuda"))
    check(torch.zeros(129, 256, device="cuda"))
    check(torch.randn(81, 256, device="cuda"))
    logits = torch.linspace(-5, 5, 256, device="cuda")[None].repeat(3, 1)
    logits.requires_grad_()
    w = qwen4_route_and_pack(logits)[1]
    v = torch.linspace(-1, 1, 8, device="cuda")
    dx, = torch.autograd.grad((w * v).sum(), logits)
    d = torch.ones_like(logits)
    d[:, ::2] *= -1
    eps = 0.002
    def loss(sign):
        return (qwen4_route_and_pack((logits + sign * eps * d).detach())[1] * v).sum()
    torch.testing.assert_close((loss(1) - loss(-1)) / (2 * eps), (dx * d).sum(), rtol=1e-3, atol=1e-4)
    print("K2 top-8, analytical backward, finite differences, ties and stable sparse worklists passed",
          torch.cuda.max_memory_allocated())
