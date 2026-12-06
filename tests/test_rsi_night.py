import copy
from datetime import date
import json
from pathlib import Path
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from rsi_dry_run import rehearsal
from rsi_orchestrator import night
from strata_kernels.rsi_tasks import curate, read_jsonl, write_jsonl


@pytest.fixture(scope="module")
def ledger():
    manifest = ROOT / "sidecars/ledger/Cargo.toml"
    subprocess.run(
        ["cargo", "build", "--release", "--locked", "--manifest-path", manifest],
        check=True,
    )
    return str(manifest.parent / "target/release/ledger")


@pytest.fixture(scope="module")
def receipt(tmp_path_factory, ledger):
    return rehearsal(
        {"paths": {"ledger_bin": ledger}},
        "dual_5060ti_16gb",
        tmp_path_factory.mktemp("scratch") / "night",
    )


def test_ledger_rejects_incomplete_or_unmatched_evidence(receipt, ledger, tmp_path):
    good = json.loads((Path(receipt["promote"]["run"]) / "comparison.json").read_text())
    raw = tmp_path / "comparison.json"

    def run(report):
        raw.write_text(json.dumps(report))
        return subprocess.run([ledger, "coding", raw], capture_output=True)

    for mutate in (
        lambda d: d["arms"].pop("stock"),
        lambda d: d["arms"]["candidate"]["results"].pop(),
        lambda d: d["arms"]["stock"]["results"][0].update(tokens=100000),
        lambda d: d["arms"]["current"]["results"][0].update(task_sha256="e" * 64),
    ):
        report = copy.deepcopy(good)
        mutate(report)
        assert run(report).returncode == 2
    good["arms"]["candidate"]["results"][-1]["passed"] = False
    out = json.loads(run(good).stdout)
    assert out["noise_floor"] == 2 and out["verdict"] == "retain"


def test_restore_failure_returns_to_previous_link(receipt, tmp_path):
    source = Path(receipt["directory"])
    day = date(2026, 1, 5)
    prior = source / "initial.safetensors"
    link = tmp_path / "active"
    link.symlink_to(prior)
    cfg = {
        "paths": dict(
            active_overlay=str(link),
            archive_dir=str(tmp_path / "archive"),
            runs_dir=str(tmp_path / "runs"),
            daily_logs_dir=str(source / "logs"),
            replay_anchor=str(source / "anchor.jsonl"),
            holdout_suite=str(source / "holdout.jsonl"),
            canary_suite=str(source / "canary.jsonl"),
        )
    }
    states = []

    class Jobs:
        def stop(self):
            pass

        def train(self, folder, current, candidate):
            candidate.write_bytes(b"new")

        def judge(self, folder, current, candidate):
            return "promote"

        def restore(self):
            states.append(link.resolve())
            if len(states) == 1:
                raise RuntimeError("readiness failure")

    with pytest.raises(RuntimeError, match="readiness failure"):
        night(cfg, day, Jobs())
    assert states[0] != prior and states[1] == link.resolve() == prior
    assert (
        json.loads(next((tmp_path / "runs").glob("*/night.json")).read_text())[
            "verdict"
        ]
        == "rollback_after_restart_failure"
    )


def test_corrections_chatter_and_holdout_exclusion(receipt, tmp_path):
    source = Path(receipt["directory"])
    day = date(2026, 1, 5)
    paths = dict(
        daily_logs_dir=str(tmp_path),
        replay_anchor=str(tmp_path / "anchor"),
        holdout_suite=str(source / "holdout.jsonl"),
        canary_suite=str(source / "canary.jsonl"),
    )
    win = dict(
        task_id="new",
        prompt="Triple x",
        verifier_type="user_correction",
        passed=True,
        response="unverified",
    )
    write_jsonl(
        tmp_path / (str(day) + ".jsonl"),
        [
            win,
            dict(win, user_correction="3*x"),
            dict(
                win,
                task_id="renamed",
                prompt=" Add one to  the input integer. ",
                user_correction="locked",
            ),
            dict(win, verifier_type="none", user_correction="chatter"),
        ],
    )
    write_jsonl(
        paths["replay_anchor"],
        [dict(text="static"), dict(text="Add one to the input integer.\nprint(1)")],
    )
    r = curate({"paths": paths}, day, tmp_path / "rlvr", tmp_path / "sft")
    assert (
        r["tasks"],
        r["static_examples"],
        r["verified_examples"],
        r["excluded_rows"],
    ) == (0, 1, 1, 2)
    assert [v.get("response", v.get("text")) for v in read_jsonl(tmp_path / "sft")] == [
        "3*x"
    ] * 3 + ["static"]
