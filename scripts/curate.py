"""Prepare the daily verified training pool and the supervised replay mixture."""

import argparse
from datetime import date
import json
from pathlib import Path
import sys
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from strata_kernels.rsi_tasks import curate, previous_day

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("config", "out-rlvr", "out-sft"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--day", type=date.fromisoformat, default=previous_day())
    a = p.parse_args()
    print(
        json.dumps(
            curate(yaml.safe_load(a.config.read_text()), a.day, a.out_rlvr, a.out_sft)
        )
    )
