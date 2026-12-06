"""Measure actual forward loss on both sides of the first Adam gate proposal."""
import argparse
import json
import sys
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from strata_kernels.basalt_loader import BasaltExperts
from strata_kernels.qwen4_model import Qwen4Model
from strata_kernels.qwen4_overlay import LoopOverlay
from strata_kernels.basalt_forward import native_sweep
from strata_kernels.loss import fused_lm_head_loss

def run(args):
    stock = json.loads(Path(args.stock).read_text())
    ids = stock["tokens"]
    torch.manual_seed(818)
    overlay = LoopOverlay(stock["base_sha256"], device="cuda:0")
    with BasaltExperts.open(Path(args.pack)) as pack:
        model = Qwen4Model(pack, profile=args.profile, overlay=overlay)
        dev = model.head_device
        labels = torch.tensor(ids[1:], device=dev)
        ce, _ = model(ids[:-1], [len(labels)], labels, passes=2)
        loss = ce / len(labels)
        loss.backward()
        grad = overlay.exit_gate.grad[0].detach()
        direction = -grad / (grad.abs() + 1e-8)
        print("initial gate gradient", grad.flatten().tolist(), flush=True)
        with torch.no_grad():
            def sweep(value=None, at=None):
                return native_sweep(pack, model.native_engine, model.expert_profile, model.profile,
                                    ids[:-1], injection=value, at=at)
            prev, _ = sweep()
            candidate, _ = sweep(prev, 12)
            prev = prev.to(model.layers[27])
            candidate = candidate.to(prev.device)
            points = {}
            for h in (-.01,-.003,-.001,0.,.001,.003,.01):
                overlay.exit_gate[0].copy_(h * direction)
                stream = overlay(prev,candidate,2)
                _, head = sweep(stream,28)
                ce, _ = fused_lm_head_loss(head.to(dev), model.head, labels, deterministic=True,
                                            native_head=pack.weight("output.weight"))
                points[h] = (ce/len(labels)).item()
                print(h, points[h], flush=True)
    data = dict(profile=args.profile, base_sha256=stock["base_sha256"], gradient=grad.flatten().tolist(),
                predicted_slope=(grad*direction).sum().item(), losses=points)
    Path(args.output).write_text(json.dumps(data,indent=2)+"\n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for arg in ("profile", "pack", "stock", "output"):
        parser.add_argument("--" + arg, required=True)
    run(parser.parse_args())
