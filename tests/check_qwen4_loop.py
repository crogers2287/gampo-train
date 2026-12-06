"""Exercise the full 40-layer trainer and extra visits to the real middle slice."""

import argparse
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from strata_kernels.basalt_loader import BasaltExperts
from strata_kernels.qwen4_overlay import LoopOverlay
from strata_kernels.qwen4_model import Qwen4Model


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pack", type=Path, required=True)
    p.add_argument("--sha256", required=True)
    p.add_argument("--profile", required=True)
    args = p.parse_args()
    tokens = [9707, 11, 1917, 0]
    torch.manual_seed(818)
    overlay = LoopOverlay(args.sha256, device="cuda:0")
    with BasaltExperts.open(args.pack) as pack, torch.no_grad():
        model = Qwen4Model(pack, profile=args.profile, overlay=overlay)
        one = model.hidden(tokens, [len(tokens)], 1)
        for t in (2, 3):
            y = model.hidden(tokens, [len(tokens)], t)
            assert torch.equal(y, one), f"zero-initialized pass {t} changed hidden output"
        overlay.exit_gate[0].fill_(0.15)
        two = model.hidden(tokens, [len(tokens)], 2)
        assert two.isfinite().all() and not torch.equal(two, one)
        overlay.exit_gate[1].fill_(-0.09)
        three = model.hidden(tokens, [len(tokens)], 3)
        assert three.isfinite().all() and not torch.equal(three, two)
        assert torch.equal(one, model.hidden(tokens, [len(tokens)], 1))
        print("T=1 bypass, T=2 and T=3 identity and nonzero-gate response passed", flush=True)
    for d in range(2):
        print(
            "device",
            d,
            "peak allocated/reserved",
            torch.cuda.max_memory_allocated(d),
            torch.cuda.max_memory_reserved(d),
        )


if __name__ == "__main__":
    main()
