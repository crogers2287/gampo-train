"""Compare training and serving precision on two BF16 inputs in the same native int8 bins."""

import argparse
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from strata_kernels.basalt_head import native_head_logprobs
from strata_kernels.basalt_loader import BasaltExperts, load_basalt_head
from strata_kernels.loss import fused_lm_head_loss


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--pack", type=Path, required=True)
    args = parser.parse_args()
    with BasaltExperts.open(args.pack) as pack:
        head = load_basalt_head(pack, "cuda")
        h = torch.full((2, 2048), 0.25, dtype=torch.bfloat16, device="cuda")
        h[1] = torch.nextafter(h[1], torch.ones_like(h[1]))
        h[:, ::32] = 1
        # Every row and every 32-column group has an unchanged maximum of one.
        assert not torch.equal(h[0], h[1]) and torch.equal(
            (127 * h[0].float()).round(), (127 * h[1].float()).round()
        )
        ids = torch.tensor([11, 11], device=h.device)
        k3, _ = fused_lm_head_loss(h, head, ids, return_token_logprobs=True, deterministic=True)
        native = native_head_logprobs(pack, h, ids)
        print("target 11, BF16 K3", k3.tolist(), "native", native.tolist(), flush=True)
        print("minimum possible max error for a common output", abs(float(k3[1] - k3[0])) / 2)
        assert native[0] == native[1]
        assert (k3[0] - k3[1]).abs() > 2e-4


if __name__ == "__main__":
    main()
