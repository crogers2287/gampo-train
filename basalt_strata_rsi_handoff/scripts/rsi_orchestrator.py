#!/usr/bin/env python3
"""
Nightly RSI Orchestrator for Basalt + Strata-Trainer (Looped Qwen4-35B-A3B).
Lifecycle:
  1. Stop basalt.service to free GPU VRAM.
  2. Curate verified daily trajectories + replay buffer.
  3. Generate T=2 rollouts & score with deterministic verifiers (RLVR/GRPO).
  4. Update standalone loop overlay over immutable .basalt NVFP4 base.
  5. Run 3-layer acceptance gate (Canary + Hidden Holdout + sidecars/ledger).
  6. Atomically promote symlink on pass, or archive & rollback on fail.
  7. Restart basalt.service (also enforced by systemd ExecStopPost).
"""

import argparse
import datetime
import logging
import os
import shutil
import subprocess
import sys
from pathlib import Path
import yaml

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("rsi_orchestrator")


def run_cmd(cmd: list[str], check: bool = True) -> subprocess.CompletedProcess:
    log.info("Running: %s", " ".join(cmd))
    return subprocess.run(cmd, check=check, text=True)


def atomic_symlink(target: Path, link_path: Path) -> None:
    tmp_link = link_path.with_suffix(".tmp_symlink")
    if tmp_link.exists() or tmp_link.is_symlink():
        tmp_link.unlink()
    tmp_link.symlink_to(target)
    os.replace(tmp_link, link_path)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--hw-profile", required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    with open(args.config, "r") as f:
        cfg = yaml.safe_load(f)

    run_id = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = Path(cfg["paths"]["runs_dir"]) / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    try:
        # 1. Stop Basalt
        if not args.dry_run:
            run_cmd(["systemctl", "stop", "basalt.service"])

        # 2. Curate daily logs
        curated_rlvr = run_dir / "rlvr_tasks.jsonl"
        curated_sft = run_dir / "sft_replay.jsonl"
        run_cmd([
            sys.executable, "scripts/curate.py",
            "--config", args.config,
            "--out-rlvr", str(curated_rlvr),
            "--out-sft", str(curated_sft),
        ])

        # 3 & 4. Train candidate loop overlay (warm-starting from active_overlay)
        candidate_path = Path(cfg["paths"]["archive_dir"]) / f"overlay_{run_id}.safetensors"
        candidate_path.parent.mkdir(parents=True, exist_ok=True)
        run_cmd([
            sys.executable, "train.py",
            "--mode", "rlvr",
            "--config", args.config,
            "--hw-profile", args.hw_profile,
            "--rlvr-data", str(curated_rlvr),
            "--sft-data", str(curated_sft),
            "--init-overlay", cfg["paths"]["active_overlay"],
            "--out-overlay", str(candidate_path),
            "--run-dir", str(run_dir),
        ])

        # 5. Automated 3-layer gate (Canary + Hidden Holdout + sidecars/ledger)
        gate_res = run_cmd([
            sys.executable, "scripts/gate.py",
            "--config", args.config,
            "--hw-profile", args.hw_profile,
            "--candidate", str(candidate_path),
            "--current", cfg["paths"]["active_overlay"],
            "--run-dir", str(run_dir),
        ], check=False)

        # 6. Promote or rollback
        if gate_res.returncode == 0:
            log.info("GATE PASSED. Promoting %s -> %s", candidate_path, cfg["paths"]["active_overlay"])
            if not args.dry_run:
                atomic_symlink(candidate_path, Path(cfg["paths"]["active_overlay"]))
        else:
            log.warning("GATE FAILED (exit %d). Keeping previous active overlay.", gate_res.returncode)

    except Exception as exc:
        log.exception("Nightly RSI pipeline failed: %s", exc)
        return 1
    finally:
        # 7. Always restart Basalt
        if not args.dry_run:
            run_cmd(["systemctl", "start", "basalt.service"], check=False)

    return 0


if __name__ == "__main__":
    sys.exit(main())
