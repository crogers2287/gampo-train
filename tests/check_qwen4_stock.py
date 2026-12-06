"""Compare every teacher-forced token of a complete packed-model run to native Basalt."""

import argparse
import hashlib
import json
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from strata_kernels.basalt_head import native_head_logprobs
from strata_kernels.loss import fused_lm_head_loss
from strata_kernels.basalt_loader import BasaltExperts
from strata_kernels.qwen4_model import Qwen4Model


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pack", type=Path, required=True)
    p.add_argument("--stock", type=Path, required=True, help="JSON from scripts/score_basalt.py")
    p.add_argument("--profile", required=True)
    args = p.parse_args()
    fixture = json.loads(args.stock.read_text())
    with args.pack.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != fixture["base_sha256"]:
            raise ValueError("native probability rows belong to another pack")
    ids = fixture["tokens"]
    expected = torch.tensor([r["logprob"] for r in fixture["rows"]])
    if [r["target"] for r in fixture["rows"]] != ids[1:]:
        raise ValueError("native reference does not cover these targets")
    with BasaltExperts.open(args.pack) as pack, torch.no_grad():
        model = Qwen4Model(pack, profile=args.profile)
        hidden = model.hidden(ids[:-1], [len(ids) - 1])
        labels = torch.tensor(ids[1:], device=hidden.device)
        logp, _ = fused_lm_head_loss(
            hidden, model.head, labels, return_token_logprobs=True, deterministic=True
        )
        native = native_head_logprobs(pack, hidden, labels)
        print(
            "trainer hidden with stock head, absolute errors:",
            (native.cpu() - expected).abs().tolist(),
            flush=True,
        )
    delta = logp.cpu() - expected
    print("stock:", expected.tolist(), "trainer:", logp.tolist(), flush=True)
    for device in range(2):
        print(
            "device",
            device,
            "peak allocated/reserved",
            torch.cuda.max_memory_allocated(device),
            torch.cuda.max_memory_reserved(device),
            flush=True,
        )
    print("absolute errors (nats/token):", delta.abs().tolist(), flush=True)
    assert delta.abs().max().item() < 1e-4


if __name__ == "__main__":
    main()
