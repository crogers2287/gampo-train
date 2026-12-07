import base64
import json
import pickle
import zlib
import pytest
from eval.lcb_hard import private_cases, SPLITS
from eval.canaries import tasks
from eval.local_swe_harness import prepare
from strata_kernels.python_verifier import run_cases
from strata_kernels.repo_verifier import run_patch


def test_data_and_private_cases():
    cohorts = [
        json.loads((SPLITS / f"lcb_v6_hard_{split}.json").read_text())["tasks"]
        for split in ("train_200", "holdout_150")
    ]
    assert list(map(len, cohorts)) == [200, 150]
    assert len({x["prompt_sha256"] for c in cohorts for x in c}) == 350
    cases = [{"input": "12", "output": "12", "testtype": "stdin"}]
    payload = base64.b64encode(zlib.compress(pickle.dumps(json.dumps(cases)))).decode()
    assert private_cases(payload) == cases
    with pytest.raises(ValueError):
        private_cases(base64.b64encode(zlib.compress(pickle.dumps(cases))).decode())


def test_case_comparisons_and_large_output():
    assert run_cases(
        "print('12.000   0')", [dict(stdin="", stdout="12 0.0")], comparison="lcb"
    )
    assert run_cases(
        "print('[3, 4]')", [dict(stdin="", stdout="[3,4]")], comparison="json"
    )
    assert not run_cases(
        "print(50000000000000001)",
        [dict(stdin="", stdout="50000000000000000")],
        comparison="lcb",
    )
    assert run_cases(
        "print('a'*70000)", [dict(stdin="", stdout="a" * 70000)], comparison="lcb"
    )


def test_patch_and_canary_cohort(tmp_path, monkeypatch):
    reg, patches = prepare(tmp_path)
    assert len(tasks() + patches) == 24
    monkeypatch.setenv("GAMPO_REPO_REGISTRY", str(reg))
    diff = "--- a/solution.py\n+++ b/solution.py\n@@ -1,2 +1,2 @@\n def clamp(value, low, high):\n-    return min(value, high)\n+    return max(low, min(value, high))\n"
    assert run_patch(patches[0], diff)
    assert not run_patch(
        patches[0], diff.replace("max(low, min(value, high))", "value")
    )


def test_pairing_preserves_behavior_logprobs():
    from eval.train_paired import match_actions

    groups = {
        "matched": [([2, 3], [-0.4, -0.5]), ([9], [-1.0])],
        "looped": [([4], [-0.8]), ([10, 11], [-0.7, -0.5])],
    }
    assert match_actions(groups) == {
        "matched": [([2], [-0.4]), ([9], [-1.0])],
        "looped": [([4], [-0.8]), ([10], [-0.7])],
    }


def test_ledger_requires_equal_real_budgets(tmp_path):
    import subprocess
    from eval.run_3arm_eval import ROOT, DECODE

    ledger = ROOT / "sidecars/ledger/target/release/ledger"
    subprocess.run(
        [
            "cargo",
            "build",
            "--release",
            "--locked",
            "--manifest-path",
            ROOT / "sidecars/ledger/Cargo.toml",
        ],
        check=True,
    )
    report = dict(
        mode="three_arm",
        base_sha256="a" * 64,
        decoding=DECODE,
        seeds=[1, 2],
        arms={},
        tasks=[
            dict(suite=v, task_id=v, task_sha256="b" * 64)
            for v in ("canary", "holdout")
        ],
    )
    for role in ("stock", "matched", "looped"):
        arm = {
            "passes": 2 if role == "looped" else 1,
            "overlay_sha256": None if role == "stock" else "c" * 64,
            "base_sha256": "a" * 64,
            "decoding": DECODE,
            "results": [
                dict(
                    r,
                    seed=s,
                    tokens=4,
                    passed=r["suite"] == "canary" or role == "looped",
                )
                for r in report["tasks"]
                for s in report["seeds"]
            ],
        }
        if role != "stock":
            arm["training"] = dict(
                sft_tokens=10,
                policy_tokens=20,
                trainable_params=7,
                train_split_sha256="e" * 64,
            )
        report["arms"][role] = arm
    dest = tmp_path / "fixture.json"
    dest.write_text(json.dumps(report))
    result = json.loads(subprocess.check_output([ledger, "coding", dest]))
    assert result["verdict"] == "improvement"
    assert result["length_vs_control"]["candidate_longer_on_shared_solves"] is None
    assert result["metrics"]["matched"]["tokens_spent_per_solve"] is None
    control = [row for row in report["arms"]["matched"]["results"] if row["suite"] == "holdout"]
    control[0].update(passed=True, tokens=3)
    control[1]["tokens"] = 9
    dest.write_text(json.dumps(report))
    result = json.loads(subprocess.check_output([ledger, "coding", dest]))
    assert result["metrics"]["matched"]["tokens_per_solved"] == 3
    assert result["metrics"]["matched"]["tokens_spent_per_solve"] == 12
    assert result["length_vs_control"] == {
        "shared_solved_trials": 1,
        "mean_extra_tokens_on_shared_solves": 1,
        "candidate_longer_on_shared_solves": True,
    }
    report["arms"]["matched"]["training"]["policy_tokens"] -= 1
    dest.write_text(json.dumps(report))
    assert subprocess.run([ledger, "coding", dest]).returncode == 2


def test_warm_adam_checkpoint_continuation(tmp_path):
    import torch
    from types import SimpleNamespace
    from strata_kernels.warm_resume import WarmResume
    from strata_kernels.qwen4_overlay import LoopOverlay
    from strata_kernels.qwen4_training import Optimizer

    torch.manual_seed(818)
    old = LoopOverlay("a" * 64, dtype=torch.bfloat16)
    opt = Optimizer(old, 1e-4)
    for p in old.parameters():
        p.grad = torch.ones_like(p)
    opt.step()
    WarmResume(tmp_path, SimpleNamespace(overlay=old), opt, {"recipe": "test"}).save(
        1, 4, 1
    )
    new = LoopOverlay("a" * 64, dtype=torch.bfloat16)
    reset = Optimizer(new, 1e-4)
    assert WarmResume(
        tmp_path, SimpleNamespace(overlay=new), reset, {"recipe": "test"}
    ).restore() == (1, 4, 1)
    for module, optimizer in [(old, opt), (new, reset)]:
        for p in module.parameters():
            p.grad = torch.full_like(p, 0.5)
        optimizer.step()
    assert all(torch.equal(x, y) for x, y in zip(opt.master, reset.master))


def test_score_native_journal_with_paired_seeds(tmp_path):
    from eval.run_3arm_eval import BASE, SEEDS, journal_digest, scored_arm, seal
    from strata_kernels.basalt_pin import file_sha256
    from strata_kernels.rsi_tasks import digest

    manifest = tmp_path / "manifest.json"
    entry = {
        "task_id": "hold",
        "prompt": "Double x",
        "verifier_type": "python_integer_expression",
        "cases": [[2, 4], [-2, -4]],
    }
    m = {"base_sha256": BASE, "tasks": [["holdout", entry]]}
    manifest.write_text(json.dumps(m))
    (tmp_path / "generation.json").write_text(
        json.dumps(
            dict(
                manifest_sha256=file_sha256(manifest),
                role="stock",
                passes=1,
                engine_sha256="f" * 64,
                overlay_sha256=None,
                hw="dual_5060ti_16gb",
            )
        )
    )
    devices = ["GPU-a", "GPU-b"]
    (tmp_path / "peak.json").write_text(json.dumps({"devices": devices, "peak_mib": [10, 11]}))
    (tmp_path / "memory.csv").write_text(
        "GPU-a, 8, 16311\nGPU-b, 11, 16311\nGPU-a, 10, 16311\nGPU-b, 5, 16311\n"
    )
    for seed in SEEDS:
        record = dict(
            suite="holdout",
            task_id="hold",
            task_sha256=digest(entry),
            seed=seed,
            tokens=3,
            answer="2*x" if seed == SEEDS[0] else "x",
        )
        file = tmp_path / (digest(["holdout", "hold", seed]) + ".json")
        file.write_text(json.dumps(record))
    result = scored_arm(m, manifest, tmp_path, "stock", 1, expected_devices=devices)
    assert result["vram"]["peak_mib"] == [10, 11]
    assert result["vram"]["total_mib"] == [16311, 16311]
    assert result["engine_sha256"] == "f" * 64
    receipt = seal(m, manifest, tmp_path, "stock")
    assert receipt["trials"] == len(SEEDS)
    assert receipt["journal_sha256"] == result["journal_sha256"]
    seal_file = tmp_path / "seal.json"
    seal_file.write_text(json.dumps(receipt))
    before = file.read_bytes()
    file.write_bytes(before + b"\n")
    assert journal_digest(m, tmp_path) != receipt["journal_sha256"]
    with pytest.raises(ValueError, match="journal seal"):
        scored_arm(m, manifest, tmp_path, "stock", 1)
    file.write_bytes(before)
    assert scored_arm(m, manifest, tmp_path, "stock", 1) == result
    seal_file.unlink()
    with pytest.raises(ValueError, match="GPU pair"):
        scored_arm(m, manifest, tmp_path, "stock", 1, expected_devices=devices[::-1])
    rows = result["results"]
    assert [x["passed"] for x in rows] == [True, False, False, False]
    record["seed"] += 1
    file.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="provenance"):
        scored_arm(m, manifest, tmp_path, "stock", 1)
    (tmp_path / "peak.json").write_text(json.dumps({"devices": devices, "peak_mib": [10, 9]}))
    with pytest.raises(ValueError, match="reported peak"):
        scored_arm(m, manifest, tmp_path, "stock", 1)


def test_contest_prelude_preserves_builtins_and_future_imports():
    code = 'from __future__ import annotations\nprint(pow(2, 10, 19) + Counter(["a"])["a"])'
    assert run_cases(code, [dict(stdin="", stdout="18")], comparison="lcb")
