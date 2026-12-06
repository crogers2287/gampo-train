"""Gate 5: Per-kernel speed (labelled tok/s) and peak max_memory_reserved benchmark for 1-pass and loop arms,
plus Strata MMQ vs tile-dequant BF16 MMA microbenchmark for native GGUF forward.

Usage (needs the GPU to itself):
  python tests\\bench_kernels.py [--steps 12] [--gguf path/to/Ling-3.0-tiny-UDx-Q3.gguf]
"""
from __future__ import annotations

import argparse
import random
import sys
import time
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import model as M
import train as T_mod
from data import packs, collate
from strata_kernels import _ext
from strata_kernels.routing import fused_route_and_pack
from strata_kernels.moe import fused_moe_experts, mmq_moe_forward_eval, pack_gguf_experts
from strata_kernels.gguf_loader import load_gguf_routed_experts


def bench_arm(arm: str, moe_kernel: str, loss_kernel: str, deterministic: bool,
              experts: str | None, examples, steps: int = 10, warmup: int = 2):
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    torch.manual_seed(1)
    m = M.LingLoop(arm=arm, site_kind="gate", experts=experts, moe_kernel=moe_kernel,
                   deterministic=deterministic, log=lambda *_: None)
    static_gb = torch.cuda.memory_allocated() / 1e9
    opt = torch.optim.AdamW(m.trainable(), lr=2e-4, betas=(0.9, 0.95), weight_decay=0.0)
    rng = random.Random(1000)
    plist = list(packs(examples, 4096, rng))
    cursor = 0

    tot_lab = 0
    t0 = None
    for st in range(warmup + steps):
        if st == warmup:
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            t0 = time.time()
            tot_lab = 0
        batch = [collate(examples, plist[(cursor + i) % len(plist)]) for i in range(2)]
        cursor += 2
        n_lab = sum(int((b[1] != -100).sum()) for b in batch)
        n_kd = sum(len(b[3][0]) if b[3] is not None else 0 for b in batch)
        for ids, labels, seg, kd in batch:
            ids, labels = ids.cuda(), labels.cuda()
            kd = tuple(t.cuda() for t in kd) if kd is not None else None
            ce, kl = T_mod.pack_loss(m, ids, labels, kd, seg, grad=True,
                                     loss_kernel=loss_kernel, deterministic=deterministic)
            loss = ce / n_lab + (kl / max(1, n_kd) if n_kd else 0.0)
            loss.backward()
        torch.nn.utils.clip_grad_norm_(m.trainable(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        if st >= warmup:
            tot_lab += n_lab

    torch.cuda.synchronize()
    dt = time.time() - t0
    tok_s = tot_lab / dt
    peak_alloc = torch.cuda.max_memory_allocated() / 1e9
    peak_res = torch.cuda.max_memory_reserved() / 1e9
    del m, opt
    torch.cuda.empty_cache()
    return {"tok_s": tok_s, "static_gb": static_gb, "peak_alloc_gb": peak_alloc, "peak_res_gb": peak_res}


@torch.no_grad()
def microbench_mmq_vs_tile(gguf_path: str):
    print(f"\n=== Microbenchmark: Tile-Dequant BF16 MMA vs Strata MMQ forward ({Path(gguf_path).name}) ===")
    entry = load_gguf_routed_experts(gguf_path, 2)[1]
    epack = pack_gguf_experts(entry, device="cuda")
    router = torch.randn(128, 1536, device="cuda", dtype=torch.float32) * 0.02
    bias = torch.zeros(128, device="cuda", dtype=torch.float32)

    for N in (1024, 4096, 8192):
        x = torch.randn(N, 1536, device="cuda", dtype=torch.bfloat16)
        lg = torch.nn.functional.linear(x.float(), router)
        idx, w, counts, offsets, sa, inv, tmap = fused_route_and_pack(lg, bias)

        def time_fn(fn, iters=20):
            for _ in range(5):
                fn()
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(iters):
                fn()
            torch.cuda.synchronize()
            return (time.perf_counter() - t0) * 1000.0 / iters

        ms_tile = time_fn(lambda: fused_moe_experts(x, w, sa, tmap, epack, top_k=8, deterministic=False))
        ms_det  = time_fn(lambda: fused_moe_experts(x, w, sa, tmap, epack, top_k=8, deterministic=True))
        ms_mmq  = (
            time_fn(lambda: mmq_moe_forward_eval(x, w, counts, offsets, sa, inv, epack, top_k=8))
            if _ext.ops().mmq_available() else float("nan")
        )
        print(f"  N={N:4d} (M={8*N:5d}, {entry['types']}): tile_mma={ms_tile:.3f} ms  det_mma={ms_det:.3f} ms  strata_mmq={ms_mmq:.3f} ms")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--gguf", default=None)
    ap.add_argument("--gguf2", default=None)
    a = ap.parse_args()

    examples = torch.load(T_mod.CACHE_DIR / "train.pt", weights_only=False)
    configs = [
        ("ref",          "ref",   "ref",   False, None),
        ("+K1/K2 int8",  "fused", "ref",   False, None),
        ("+K3 loss",     "fused", "fused", False, None),
        ("+K4 det",      "fused", "fused", True,  None),
    ]
    if a.gguf:
        configs.append(("+UDx-Q3 GGUF", "fused", "fused", False, a.gguf))
    if a.gguf2:
        configs.append(("+UDx-Q6 GGUF", "fused", "fused", False, a.gguf2))

    for arm in ("onepass", "loop"):
        print(f"\n=== Gate 5: arm={arm} (pack=4096, accum=2, {a.steps} steps) ===", flush=True)
        print(f"  {'config':<14s} {'lab tok/s':>10s} {'speedup':>8s} {'static GB':>10s} {'peak alloc':>11s} {'peak res':>10s}")
        base_tps = None
        for name, mk, lk, det, exp in configs:
            r = bench_arm(arm, mk, lk, det, exp, examples, steps=a.steps)
            if base_tps is None:
                base_tps = r["tok_s"]
            sp = r["tok_s"] / base_tps
            print(f"  {name:<14s} {r['tok_s']:10.1f} {sp:7.2f}x {r['static_gb']:10.2f} {r['peak_alloc_gb']:11.2f} {r['peak_res_gb']:10.2f}", flush=True)

    if a.gguf:
        microbench_mmq_vs_tile(a.gguf)
    if a.gguf2:
        microbench_mmq_vs_tile(a.gguf2)


if __name__ == "__main__":
    main()
