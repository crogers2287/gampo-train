"""K3 parity on the real 248320 x 2048 head, with a streaming FP64 oracle."""
import argparse
from pathlib import Path
import sys
import tempfile

import numpy as np

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from strata_kernels.basalt_loader import BasaltExperts, load_q8_head
from strata_kernels.loss import fused_lm_head_loss
from check_basalt_tile import build_reference


def reference(h, head, labels, anchor, upstream, beta):
    # Different tile boundaries and independent torch reductions. Build the
    # small objective graph over the sparse logits and the log normalizer only.
    pos, ids, teacher_lps = anchor
    x = h.double()
    lse = x.new_full((len(x),), -torch.inf)
    def logits(w):
        return (x @ w.double().T).bfloat16().double()
    for w in head.split(1152):
        lse = torch.logaddexp(lse, logits(w).logsumexp(dim=1))
    lse.requires_grad_()
    target_w = head[labels.clamp_min(0)].double()
    z = (x * target_w).sum(1).bfloat16().double()
    logp = (z - lse).masked_fill(labels < 0, 0)
    az = (x[pos, None] * head[ids].double()).sum(-1).bfloat16().double().requires_grad_()
    lq = az - lse[pos, None]
    lp = teacher_lps.double()
    p = lp.exp()
    po = 1 - p.sum(1)
    kl = ((p * (lp - lq)).sum(1) + po * (po.log() - torch.log1p(-lq.exp().sum(1)))).sum()
    cost = (logp * upstream).sum() + beta * kl
    dlse, daz = torch.autograd.grad(cost, (lse, az))
    grad = target_w * upstream.masked_fill(labels < 0, 0)[:, None]
    grad[pos] += (daz[:, :, None] * head[ids].double()).sum(1)
    for start in range(0, len(head), 1152):
        w = head[start:start + 1152]
        probs = (logits(w) - lse.detach()[:, None]).exp()
        grad += (dlse[:, None] * probs) @ w.double()
    return logp.detach(), kl.detach(), grad


def run(head):
    torch.manual_seed(128)
    dev = head.device
    h = torch.randn(6, 2048, device=dev, dtype=torch.bfloat16).requires_grad_()
    labels = torch.tensor([0, 4095, 4096, 248319, -100, -100], device=dev)
    pos = torch.tensor([1, 4], device=dev)
    ids = torch.arange(4094, 4110, device=dev).repeat(2, 1)
    ids[:, -1] = 248319
    lp = torch.linspace(0.002, 0.07, 16, device=dev).log().repeat(2, 1)
    anchor = pos, ids, lp
    upstream = torch.tensor([1.0, -0.75, 0.0, 0.25, 0.5, 1.0], device=dev)
    beta = 0.3
    ref_logp, ref_kl, ref_grad = reference(h.detach(), head, labels, anchor, upstream, beta)
    def evaluate(det):
        logp, _, kl = fused_lm_head_loss(h, head, labels, anchor=anchor, deterministic=det,
                                         c_tile=3, return_token_logprobs=True)
        dx, = torch.autograd.grad((logp * upstream).sum() + beta * kl, h)
        torch.testing.assert_close(logp.double(), ref_logp, atol=1e-4, rtol=0)
        torch.testing.assert_close(kl.double(), ref_kl, atol=1e-4, rtol=0)
        err = (dx.double() - ref_grad).norm() / ref_grad.norm()
        assert err < 0.012 and dx[2].count_nonzero() == 0 and dx[5].count_nonzero() == 0
        print(f"deterministic={det} logp abs={(logp-ref_logp).abs().max().item():.3g} "
              f"KL abs={abs(kl-ref_kl).item():.3g} dh rel={err.item():.3g}")
        return logp, kl, dx
    fixed = evaluate(True)
    for x, y in zip(fixed, evaluate(True)):
        assert torch.equal(x, y)
    evaluate(False)
    ce, _ = fused_lm_head_loss(h, head, labels, deterministic=True)
    torch.testing.assert_close(ce.double(), -ref_logp.sum(), atol=1e-4, rtol=0)
    print("allocator peak bytes", torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pack", type=Path, required=True)
    parser.add_argument("--basalt-source", type=Path, required=True)
    args = parser.parse_args()
    assert torch.cuda.get_device_capability() == (12, 0)
    with BasaltExperts.open(args.pack) as pack:
        head = load_q8_head(pack, "cuda")
    assert head.shape == (248320, 2048)
    # Independent coordinates in the pinned pack, including the last output row.
    with tempfile.TemporaryDirectory() as tmp, args.pack.open("rb") as file:
        decode = build_reference(args.basalt_source, tmp, "dequantize_row_q8_0")
        for row in (0, 4095, 4096, 248319):
            file.seek(18958254080 + 2189742080 + row * 64 * 34)
            raw = np.frombuffer(file.read(64 * 34), dtype=np.uint8)
            out = np.empty(2048, dtype=np.float32)
            decode(raw.ctypes.data, out.ctypes.data, out.size)
            assert torch.equal(torch.from_numpy(out).bfloat16(), head[row].cpu())
    run(head)
