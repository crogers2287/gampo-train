"""K4 packed-vs-solo causal loss and input gradients through real Qwen4 blocks."""
import argparse
from pathlib import Path
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from strata_kernels.basalt_loader import BasaltExperts, load_basalt_head
from strata_kernels.loss import fused_lm_head_loss
from strata_kernels.moe import fused_moe_forward, pack_basalt_experts
from strata_kernels.qwen4_sequence import PackedGDN, PackedQSA, GatedResidual


def run(pack, layer, mixer_type, head, x):
    # A complete attention + routed/shared MoE layer, including both four-stream sites.
    prefix = f"blk.{layer}."
    def w(suffix, dtype=torch.bfloat16):
        return pack.weight(prefix + suffix).decode(device="cuda", dtype=dtype)
    attn_gate = GatedResidual(pack, layer, "attn", "cuda")
    ffn_gate = GatedResidual(pack, layer, "ffn", "cuda")
    mix = mixer_type(pack, layer, "cuda")
    experts = pack_basalt_experts(pack, layer, "cuda")
    router = w("ffn_gate_inp.weight", torch.float32)
    gu, up, down, shared_gate = [w("ffn_" + name + "_shexp.weight") for name in ("gate","up","down","gate_inp")]
    def score(streams, lengths):
        streams = streams.detach().requires_grad_()
        a, b = attn_gate(streams)
        residual = streams + b[...,None] * mix(a, lengths)[:,None]
        a, b = ffn_gate(residual)
        shared = F.linear(F.silu(F.linear(a, gu)) * F.linear(a, up), down) * F.linear(a, shared_gate).sigmoid()
        routed = fused_moe_forward(a[None], router, None, experts, deterministic=True)[0]
        out = residual + b[...,None] * (shared + routed)[:,None]
        labels = torch.full((len(out),), -100, device=out.device, dtype=torch.long)
        labels[2] = 248319
        # Fixed probe into one residual stream using the real full vocabulary projection.
        ce, _ = fused_lm_head_loss(out[:,0].contiguous(), head, labels, deterministic=True)
        dx, = torch.autograd.grad(ce, streams)
        assert dx[:2].count_nonzero() and dx.isfinite().all() and dx[3:].count_nonzero() == 0
        return ce.detach(), dx.detach()
    solo = score(x[:5], [5])
    packed = score(x, [5,3])
    repeat = score(x, [5,3])
    err = abs(solo[0].item() - packed[0].item())
    grad_err = (solo[1].float() - packed[1][:5].float()).norm() / solo[1].float().norm()
    print(f"layer {layer} CE difference {err:.8g} nats/token, relative gradient {grad_err.item():.8g}",
          flush=True)
    assert err < 1e-4 and grad_err < 0.012
    assert all(torch.equal(a,b) for a,b in zip(packed, repeat))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--pack", type=Path, required=True)
    args = parser.parse_args()
    torch.manual_seed(30)
    with BasaltExperts.open(args.pack) as pack:
        head = load_basalt_head(pack, "cuda")
        x = torch.randn(8,4,2048,device="cuda",dtype=torch.bfloat16)
        for layer, cls in ((0,PackedGDN), (3,PackedQSA)):
            run(pack, layer, cls, head, x)
    print("peak allocated/reserved", torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved())
