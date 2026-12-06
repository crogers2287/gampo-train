"""Run the canary, locked-holdout and matched ledger checks for one candidate."""

import argparse
import json
from pathlib import Path
import subprocess
import sys
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from strata_kernels.rsi_eval import live_nightly


def gate(config, profile, current, candidate, folder, *, evidence=None):
    report = (
        live_nightly(config, profile, current, candidate, folder)
        if evidence is None
        else evidence
    )
    file = folder / "comparison.json"
    file.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    binary = Path(config["paths"]["ledger_bin"])
    if not binary.is_absolute():
        binary = ROOT / binary
    result = subprocess.run(
        [binary, "coding", file], check=True, capture_output=True, text=True
    )
    verdict = json.loads(result.stdout)
    (folder / "gate.json").write_text(
        json.dumps(verdict, indent=2, allow_nan=False) + "\n"
    )
    return verdict


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("config", "run-dir", "current", "candidate"):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument("--hw-profile", required=True)
    a = p.parse_args()
    verdict = gate(
        yaml.safe_load(a.config.read_text()),
        a.hw_profile,
        a.current,
        a.candidate,
        a.run_dir,
    )
    print(json.dumps(verdict))
    sys.exit(0 if verdict["verdict"] == "promote" else 3)
