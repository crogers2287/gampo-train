"""Compare the streaming stock-anchor target with the independent Basalt top-16 rows."""
import argparse
import json
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from strata_kernels.basalt_head import native_anchor
from strata_kernels.basalt_loader import BasaltExperts
from strata_kernels.qwen4_model import Qwen4Model


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("pack", "stock", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--profile", required=True)
    args = p.parse_args()
    stock = json.loads(args.stock.read_text())
    ids = stock["tokens"][:-1]
    with BasaltExperts.open(args.pack) as pack, torch.no_grad():
        assert pack.sha256() == stock["base_sha256"]
        model = Qwen4Model(pack, profile=args.profile)
        h = model.hidden(ids, [len(ids)], passes=1)
        _, top_ids, top_lps = native_anchor(pack, h, torch.arange(len(ids), device=h.device))
    errors = []
    for row, expected in enumerate(stock["rows"]):
        actual = dict(zip(top_ids[row].tolist(), top_lps[row].tolist()))
        reference = dict(zip(expected["top_ids"], expected["top_logprobs"]))
        if set(actual) != set(reference):
            raise AssertionError(f"stock top-16 membership differs at row {row}")
        errors.append(max(abs(actual[k] - v) for k, v in reference.items()))
    result = dict(profile=args.profile, base_sha256=stock["base_sha256"], top16_max_errors=errors)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    assert max(errors) <= 1e-4, errors


if __name__ == "__main__":
    main()
