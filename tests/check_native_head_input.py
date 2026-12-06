"""Isolate head arithmetic using FP32 rows captured from the stock engine's verifier."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from strata_kernels.basalt_loader import BasaltExperts, load_basalt_head
from strata_kernels.basalt_head import native_head_logprobs
from strata_kernels.loss import fused_lm_head_loss


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pack", type=Path, required=True)
    p.add_argument("--stock", type=Path, required=True)
    p.add_argument("--hidden-f32", type=Path, required=True)
    args = p.parse_args()
    rows = json.loads(args.stock.read_text())["rows"]
    hidden = torch.from_numpy(np.fromfile(args.hidden_f32, "<f4").reshape(len(rows), 2048)).cuda()
    target = torch.tensor([r["target"] for r in rows], device=hidden.device)
    expected = torch.tensor([r["logprob"] for r in rows], device=hidden.device)
    with BasaltExperts.open(args.pack) as pack:
        head = load_basalt_head(pack, hidden.device)
        full, _ = fused_lm_head_loss(
            hidden.bfloat16(), head, target, return_token_logprobs=True, deterministic=True
        )
        del head
        scores = native_head_logprobs(pack, hidden, target)
        err = (scores - expected).abs()
        print("same stock input, native head max error", float(err.max()), flush=True)
        print("same stock input, BF16 K3 per-target errors", (full - expected).abs().tolist(), flush=True)
        print("peak allocated/reserved", torch.cuda.max_memory_allocated(), torch.cuda.max_memory_reserved())
        assert err.max() < 1e-4


if __name__ == "__main__":
    main()
