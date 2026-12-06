"""Gate 3: Full 600-item held-out eval parity (stock + 2c-loop-r64 adapter; optional native UDx-Q3 GGUF).

Usage (needs the GPU to itself):
  python tests\\check_eval_parity.py [--gguf path/to/Ling-3.0-tiny-UDx-Q3.gguf]
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import model as M
import train as T_mod

ADAPTER_2C = os.environ.get("LING_ADAPTER", str(ROOT / "runs" / "2c-loop-r64" / "adapter-final.safetensors"))


def run_eval(m, items, T, label):
    t0 = time.time()
    r = T_mod.evaluate(m, items, T=T)
    dt = time.time() - t0
    print(f"  {label:<32s} NLL={r['nll']:.5f}  KL={r['kl']:.5f}  top1={r['top1']:.4f}  ({dt:.1f}s)", flush=True)
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", default=None, help="Optional native UDx-Q3 GGUF to compare against llama.cpp-loop 0.4317")
    ap.add_argument("--adapter", default=str(ADAPTER_2C))
    ap.add_argument("--deterministic", action="store_true")
    a = ap.parse_args()

    items = T_mod.load_eval(0)  # all 600 items
    print(f"Loaded {len(items)} held-out items from {T_mod.GAP_ITEMS}", flush=True)

    m = M.LingLoop(arm="loop", moe_kernel="ref", deterministic=a.deterministic)
    m.eval()

    print("\n--- Int8 experts: stock (T=1) & 2c-loop-r64 (T=2) ---")
    M.MoE.kernel_mode = "ref"
    r_stock_ref = run_eval(m, items, T=1, label="stock   ref   (int8)")
    M.MoE.kernel_mode = "fused"
    r_stock_fus = run_eval(m, items, T=1, label="stock   fused (int8)")

    m.load_adapter(a.adapter)
    M.MoE.kernel_mode = "ref"
    r_adp_ref = run_eval(m, items, T=2, label="2c-loop ref   (int8)")
    M.MoE.kernel_mode = "fused"
    r_adp_fus = run_eval(m, items, T=2, label="2c-loop fused (int8)")

    d_stock = abs(r_stock_fus["nll"] - r_stock_ref["nll"])
    d_adp = abs(r_adp_fus["nll"] - r_adp_ref["nll"])
    ok = (d_stock <= 0.001) and (d_adp <= 0.001)
    print(f"\nInt8 parity diffs: stock={d_stock:.5f} (<=0.001), 2c-loop={d_adp:.5f} (<=0.001) -> {'PASS' if ok else 'FAIL'}")

    if a.gguf:
        del m
        torch.cuda.empty_cache()
        print(f"\n--- Native GGUF experts: {a.gguf} ---")
        mg = M.LingLoop(arm="base", experts=a.gguf, moe_kernel="fused", deterministic=a.deterministic)
        mg.eval()
        r_q3 = run_eval(mg, items, T=1, label="stock   fused (native GGUF)")
        print(f"  Static VRAM allocated: {torch.cuda.memory_allocated() / 1e9:.2f} GB")
        print(f"  vs llama.cpp-loop engine reference 0.4317: diff={r_q3['nll'] - 0.4317:+.5f} nats/tok")

    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
