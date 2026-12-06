"""Full-width real GDN, QSA and four-stream residual gates under document packing."""
import argparse
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from strata_kernels.basalt_loader import BasaltExperts
from strata_kernels.qwen4_sequence import GatedResidual, PackedGDN, PackedQSA, refine_streams


def check_refinement():
    # Full hidden width, four residual streams, rank 16 and a learned step vector.
    shapes = [(2,4,2048), (2,4,2048), (16,2048), (2048,16), (16,), (4,1)]
    args = [(torch.randn(shape, device="cuda", dtype=torch.double) * .02).requires_grad_()
            for shape in shapes]
    grad_out = torch.randn_like(args[0])
    def objective(values):
        return (refine_streams(*values) * grad_out).sum()
    gradients = torch.autograd.grad(objective(args), args)
    eps = 1e-5
    for i, (param, grad) in enumerate(zip(args, gradients)):
        direction = torch.randn_like(param)
        vals = [a.detach() for a in args]
        vals[i] = param.detach() + eps*direction
        hi = objective(vals)
        vals[i] = param.detach() - eps*direction
        lo = objective(vals)
        torch.testing.assert_close((hi-lo)/(2*eps), (grad*direction).sum(), atol=1e-6, rtol=1e-6)
    assert torch.equal(refine_streams(*args[:-1], torch.zeros_like(args[-1])), args[0])


def check_recurrence(mixer, x):
    # FP64 recurrence in Basalt value-head order. Compare both the projected
    # output and its derivative into the actual frozen layer input.
    x = x.detach().requires_grad_()
    q, k, v, g, beta = mixer.project(x, [len(x)])
    def normalized(t):
        t = t.squeeze(0).double()
        return t * torch.rsqrt(t.square().sum(-1, keepdim=True) + 1e-6)
    q, k = normalized(q), normalized(k)
    state = x.new_zeros((32,128,128), dtype=torch.float64)
    rows = []
    for t in range(len(x)):
        state = state * g[0,t].double().exp()[:,None,None]
        err = v[0,t].double() - (state * k[t,:, :,None]).sum(1)
        state = state + k[t,:,:,None] * (beta[0,t,:,None].double() * err)[:,None,:]
        rows.append((state * q[t,:,:,None]).sum(1) / 128**0.5)
    expected = mixer.finish(x, torch.stack(rows).to(x.dtype))
    actual = mixer(x, [len(x)])
    upstream = torch.randn_like(x)
    dx, = torch.autograd.grad(actual, x, upstream)
    ref_dx, = torch.autograd.grad(expected, x, upstream)
    for name, result, ref in (("y",actual,expected), ("dx",dx,ref_dx)):
        error = (result.float()-ref.float()).norm() / ref.float().norm()
        print(f"GDN recurrent FP64 reference {name} relative L2 {error.item():.6g}", flush=True)
        assert error < 0.012


def check_mixer(mixer, x):
    def run(x, lengths):
        x = x.detach().requires_grad_()
        out = mixer(x, lengths)
        dx, = torch.autograd.grad(out[2].float().square().sum(), x)
        assert dx[:3].isfinite().all() and dx[:2].count_nonzero() and not dx[3:].count_nonzero()
        return out.detach(), dx
    a, dx = run(x, [5, 3])
    solo, sx = run(x[:5], [5])
    b, dx2 = run(x, [5, 3])
    assert torch.equal(a, b) and torch.equal(dx, dx2)
    torch.testing.assert_close(a[:5].float(), solo.float(), atol=.003, rtol=.012)
    torch.testing.assert_close(dx[:5].float(), sx.float(), atol=.003, rtol=.012)
    changed = x.clone()
    changed[3:] = -changed[3:]
    perturbed, _ = run(changed, [5,3])
    assert torch.equal(perturbed[:3], a[:3])
    # Differentiate a token in document two to test history reset in both directions.
    inp = x.detach().requires_grad_()
    out = mixer(inp, [5,3])
    dx, = torch.autograd.grad(out[-1].float().square().sum(), inp)
    assert dx[:5].count_nonzero() == 0 and dx[5:-1].count_nonzero() and dx.isfinite().all()
    print(type(mixer).__name__, "packed causality, gradients and repeatability passed", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--pack", type=Path, required=True)
    args = p.parse_args()
    torch.manual_seed(76)
    check_refinement()
    x = torch.randn(8, 2048, device="cuda", dtype=torch.bfloat16)
    with BasaltExperts.open(args.pack) as pack:
        for cls, layer in [(PackedGDN, 0), (PackedQSA, 3)]:
            mixer = cls(pack, layer, "cuda")
            check_mixer(mixer, x)
            if cls is PackedGDN:
                check_recurrence(mixer, x[:5])
        gate = GatedResidual(pack, 0, "attn", "cuda").double()
        s = torch.randn(2,4,2048, dtype=torch.float64, device="cuda", requires_grad=True)
        a, b = gate(s)
        da, db = torch.randn_like(a), torch.randn_like(b)
        direction = torch.randn_like(s)
        grad, = torch.autograd.grad((a*da).sum()+(b*db).sum(), s)
        def obj(z):
            a, b = gate(z)
            return (a*da).sum()+(b*db).sum()
        eps = 1e-5
        fd = (obj(s.detach()+eps*direction) - obj(s.detach()-eps*direction)) / (2*eps)
        torch.testing.assert_close((grad*direction).sum(), fd, atol=1e-6, rtol=1e-6)
    print("4-stream directional derivative and allocator peaks", torch.cuda.max_memory_allocated(),
          torch.cuda.max_memory_reserved())
