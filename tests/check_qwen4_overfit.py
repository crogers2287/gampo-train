"""Overfit one fixed teacher-forced minibatch through the real two-pass native overlay."""

import argparse
import json
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from strata_kernels.basalt_loader import BasaltExperts
from strata_kernels.qwen4_model import Qwen4Model
from strata_kernels.qwen4_overlay import LoopOverlay


def check(args):
    stock = json.loads(args.stock.read_text())
    ids = stock["tokens"]
    torch.manual_seed(818)
    overlay = LoopOverlay(stock["base_sha256"], device="cuda:0")
    opt = torch.optim.Adam(overlay.parameters(), lr=args.lr)
    initial_ce = -sum(row["logprob"] for row in stock["rows"]) / len(stock["rows"])
    losses, grads = [], []
    with BasaltExperts.open(args.pack) as pack:
        model = Qwen4Model(pack, profile=args.profile, overlay=overlay)
        labels = torch.tensor(ids[1:], device=model.head_device)
        for step in range(args.steps + 1):
            opt.zero_grad(set_to_none=True)
            with torch.set_grad_enabled(step < args.steps):
                ce, _ = model(ids[:-1], [len(labels)], labels, passes=2)
                loss = ce / len(labels)
            losses.append(loss.item())
            if step == 0 and abs(losses[0] - initial_ce) > 1e-4:
                raise AssertionError(f"zero-gate T=2 loss {losses[0]} differs from stock {initial_ce}")
            if step != args.steps:
                loss.backward()
                active = {k: p.grad[0].float().norm().item() for k, p in overlay.named_parameters()}
                if not all(torch.isfinite(p.grad).all() and p.grad[1].count_nonzero() == 0
                           for p in overlay.parameters()):
                    raise AssertionError("nonfinite gradient or an update to the unused T=3 slot")
                grads.append(active)
                if active["exit_gate"] <= 0 or (step and min(active.values()) <= 0):
                    raise AssertionError(f"inactive learned parameters at step {step}: {active}")
                opt.step()
            print(json.dumps(dict(step=step, loss=losses[-1], gradients=grads[-1] if step < args.steps else {})), flush=True)
    result = dict(profile=args.profile, base_sha256=stock["base_sha256"], tokens=ids, lr=args.lr,
                  losses=losses, gradient_norms=grads, peak_reserved_bytes=[torch.cuda.max_memory_reserved(i) for i in range(2)])
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    assert all(b < a for a, b in zip(losses, losses[1:])), losses


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--pack", type=Path, required=True)
    p.add_argument("--stock", type=Path, required=True)
    p.add_argument("--profile", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--steps", type=int, default=4)
    p.add_argument("--lr", type=float, default=0.01)
    args = p.parse_args()
    if args.steps < 2 or args.lr <= 0:
        p.error("expected at least two steps and a positive learning rate")
    check(args)
