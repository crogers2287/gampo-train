"""Compare an incremental native verifier with independent full-document middle passes."""

import argparse
import json
import os
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.score_basalt import score
from strata_kernels.basalt_loader import BasaltExperts
from strata_kernels.qwen4_model import Qwen4Model
from strata_kernels.qwen4_overlay import LoopOverlay


def check(args):
    fixture = json.loads(args.stock.read_text())
    ids = fixture["tokens"]
    torch.manual_seed(818)
    dtype = {"fp32": torch.float32, "bf16": torch.bfloat16}[args.dtype]
    overlay = LoopOverlay(fixture["base_sha256"], device="cuda:0", dtype=dtype)
    flags = [
        str(args.engine), "--serve", "--model", str(args.pack), "--gpu", "0,1",
        "--gpu-mode", "split", "--diag-gpu-cut", "20", "--max-context", "256",
        "--prompt-cache", "0", "--prefill", "256", "--short-read", "256",
        "--expert-profile", os.environ["GAMPO_EXPERT_PROFILE"],
    ]
    os.environ["GAMPO_GROUPED_NVFP4"] = "1"
    if args.profile == "5060ti_16gb_plus_5070_12gb":
        os.environ["GAMPO_MIDDLE_ON_GPU1"] = "1"
    else:
        os.environ.pop("GAMPO_MIDDLE_ON_GPU1", None)
    results = dict(base_sha256=fixture["base_sha256"], profile=args.profile, tokens=ids, overlay_dtype=args.dtype)
    with BasaltExperts.open(args.pack) as pack, torch.no_grad():
        model = Qwen4Model(pack, profile=args.profile, overlay=overlay)
        for case, passes in (("zero", 2), ("two", 2), ("three", 3), ("bypass", 1)):
            if case == "two":
                overlay.exit_gate[0].fill_(0.15)
            if case == "three":
                overlay.exit_gate[1].fill_(-0.09)
            path = args.output.parent / f"overlay_{case}.safetensors"
            overlay.save(path)
            expected = torch.tensor([r["logprob"] for r in fixture["rows"]])
            if case in ("two", "three"):
                expected, _ = model(ids[:-1], [len(ids) - 1], torch.tensor(ids[1:]),
                                    passes=passes, token_logprobs=True)
                expected = expected.cpu()
            torch.cuda.empty_cache()
            got = score(flags + ["--loop-overlay", str(path), "--loop-passes", str(passes)], ids)
            observed = torch.tensor([r["logprob"] for r in got["rows"]])
            error = (expected - observed).abs().max().item()
            results[case] = dict(expected=expected.tolist(), observed=observed.tolist(), max_error=error)
            args.output.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
            print(case, "maximum error", error, flush=True)
            if not error <= 0.0001:
                raise AssertionError(f"incremental verifier differs on {case}: {results[case]}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("engine", "pack", "stock", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--profile", required=True)
    parser.add_argument("--dtype", choices=("fp32", "bf16"), default="fp32")
    check(parser.parse_args())
