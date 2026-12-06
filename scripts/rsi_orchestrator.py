#!/usr/bin/env python3
"""Curate, train, judge and atomically publish an overlay within one maintenance window."""

import argparse
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
from uuid import uuid4

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from strata_kernels.basalt_pin import file_sha256
from strata_kernels.rsi_tasks import curate, previous_day


def publish(target, link):
    pending = link.with_name(f".{link.name}.{uuid4().hex}")
    try:
        pending.symlink_to(target.resolve(strict=True))
        os.replace(pending, link)
        fd = os.open(link.parent, os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    finally:
        pending.unlink(missing_ok=True)


def execute(command, deadline, log, env):
    with log.open("ab") as stream:
        proc = subprocess.Popen(
            command,
            cwd=ROOT,
            env=env,
            stdout=stream,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            return proc.wait(timeout=max(0, deadline - time.monotonic()))
        finally:
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()


class LiveNight:
    def __init__(self, config, file, hw):
        self.file, self.hw = file, hw
        self.env = os.environ.copy()
        paths = config["paths"]
        for key, name in (
            ("loop_engine", "GAMPO_LOOP_ENGINE"),
            ("loop_engine", "GAMPO_BASALT_ENGINE"),
            ("expert_profile", "GAMPO_EXPERT_PROFILE"),
            ("repo_registry", "GAMPO_REPO_REGISTRY"),
        ):
            if key in paths:
                self.env[name] = paths[key]
        self.service = config.get("inference_service", "basalt.service")
        self.readiness = config.get("inference_ready_url")
        self.deadline = time.monotonic() + 60 * float(
            config["gating"]["max_nightly_runtime_minutes"]
        )

    def stop(self):
        subprocess.run(["systemctl", "stop", self.service], check=True, timeout=120)

    def restore(self):
        subprocess.run(["systemctl", "start", self.service], check=True, timeout=300)
        subprocess.run(
            ["systemctl", "is-active", "--quiet", self.service], check=True, timeout=10
        )
        if self.readiness:
            from urllib.request import urlopen

            end = time.monotonic() + 180
            while True:
                try:
                    with urlopen(self.readiness, timeout=5) as response:
                        if response.status == 200:
                            return
                except OSError:
                    pass
                if time.monotonic() >= end:
                    raise RuntimeError("inference readiness deadline expired")
                time.sleep(2)

    def invoke(self, args, folder, allowed=(0,)):
        status = execute(
            [sys.executable, *args], self.deadline, folder / "commands.log", self.env
        )
        if status not in allowed:
            raise RuntimeError(
                f"{args[0]} exited {status}. See {folder / 'commands.log'}"
            )
        return status

    def train(self, folder, current, candidate):
        self.invoke(
            [
                "train.py",
                "--mode",
                "rlvr",
                "--config",
                self.file,
                "--hw-profile",
                self.hw,
                "--rlvr-data",
                folder / "tasks.jsonl",
                "--sft-data",
                folder / "replay.jsonl",
                "--init-overlay",
                current,
                "--out-overlay",
                candidate,
                "--run-dir",
                folder,
            ],
            folder,
        )

    def judge(self, folder, current, candidate):
        status = self.invoke(
            [
                "scripts/gate.py",
                "--config",
                self.file,
                "--hw-profile",
                self.hw,
                "--candidate",
                candidate,
                "--current",
                current,
                "--run-dir",
                folder,
            ],
            folder,
            allowed=(0, 3),
        )
        verdict = json.loads((folder / "gate.json").read_text())["verdict"]
        if (status, verdict) not in ((0, "promote"), (3, "retain")):
            raise RuntimeError("ledger verdict and exit status disagree")
        return verdict


@contextmanager
def locked(archive):
    archive.mkdir(parents=True, exist_ok=True)
    with (archive / ".night.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def night(config, day, jobs):
    paths = config["paths"]
    active, archive = Path(paths["active_overlay"]), Path(paths["archive_dir"])
    with locked(archive):
        runs = Path(paths["runs_dir"])
        runs.mkdir(parents=True, exist_ok=True)
        folder = Path(tempfile.mkdtemp(prefix=f"{day}-", dir=runs))
        candidate = archive / f"overlay_{folder.name}.safetensors"
        if not active.is_symlink():
            raise ValueError("active_overlay must be an initialized symlink")
        current = active.resolve(strict=True)
        before = file_sha256(current)
        audit = dict(active_before=before, candidate=str(candidate), run=str(folder))
        stopped = False
        promoted = False
        try:
            audit["curation"] = curate(
                config, day, folder / "tasks.jsonl", folder / "replay.jsonl"
            )
            if not audit["curation"]["tasks"]:
                audit["verdict"] = "no_tasks"
            else:
                stopped = True
                jobs.stop()
                jobs.train(folder, current, candidate)
                audit["candidate_sha256"] = file_sha256(candidate)
                verdict = jobs.judge(folder, current, candidate)
                if (
                    active.resolve(strict=True) != current
                    or file_sha256(current) != before
                ):
                    raise RuntimeError("active overlay changed during evaluation")
                if file_sha256(candidate) != audit["candidate_sha256"]:
                    raise RuntimeError("candidate changed during evaluation")
                if verdict == "promote":
                    publish(candidate, active)
                    promoted = True
                elif verdict != "retain":
                    raise ValueError("unknown ledger verdict")
                audit["verdict"] = verdict
        except BaseException as exc:
            audit["error"] = str(exc) or type(exc).__name__
            raise
        finally:
            try:
                if stopped:
                    try:
                        jobs.restore()
                    except BaseException as exc:
                        audit["restore_error"] = str(exc)
                        if promoted:
                            publish(current, active)
                            audit["verdict"] = "rollback_after_restart_failure"
                            jobs.restore()
                        raise
                    audit["inference_ready"] = True
            finally:
                audit["active_after"] = file_sha256(active)
                (folder / "night.json").write_text(json.dumps(audit, indent=2) + "\n")
        return audit


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--config",
        type=Path,
        default=ROOT / "basalt_strata_rsi_handoff/configs/rsi_config.yaml",
    )
    p.add_argument(
        "--hw-profile",
        choices=["dual_5060ti_16gb", "5060ti_16gb_plus_5070_12gb"],
        default="5060ti_16gb_plus_5070_12gb",
    )
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--output", type=Path, help="new directory for dry-run receipts")
    args = p.parse_args()
    config = yaml.safe_load(args.config.read_text())
    if args.dry_run:
        from rsi_dry_run import rehearsal

        result = rehearsal(config, args.hw_profile, args.output)
    else:
        if args.output:
            p.error("--output applies to --dry-run")

        def terminate(signum, frame):
            raise InterruptedError(f"night interrupted by signal {signum}")

        signal.signal(signal.SIGTERM, terminate)
        result = night(
            config,
            previous_day(),
            LiveNight(config, args.config.resolve(), args.hw_profile),
        )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
