"""Exercise both nightly decisions in a new directory using deterministic fixture answers."""

from datetime import date
from pathlib import Path
import tempfile
import torch
from safetensors.torch import save_file

from gate import gate
from rsi_orchestrator import night
from strata_kernels.qwen4_rollouts import verify
from strata_kernels.rsi_tasks import digest, write_jsonl
from strata_kernels.rsi_eval import load_suites, plan
from strata_kernels.basalt_pin import file_sha256


class FixtureNight:
    def __init__(self, config, hw):
        self.config, self.hw, self.sequence, self.events = config, hw, 0, []

    def stop(self):
        self.events.append("stop")

    def restore(self):
        self.events.append("ready")

    def train(self, folder, current, candidate):
        self.events.append("train")
        self.sequence += 1
        save_file({"fixture": torch.tensor([self.sequence])}, candidate)

    def judge(self, folder, current, candidate):
        self.events.append("gate")
        tasks = load_suites(self.config["paths"])
        seeds = [818, 819]
        protocol = {"max_new_tokens": 128, "temperature": 0.2}
        base = digest("dry-run fixture base")
        report = plan(tasks, base, seeds, protocol)
        for role, weight in (
            ("stock", None),
            ("current", current),
            ("candidate", candidate),
        ):
            rows = []
            for suite, task in tasks:
                answer = (
                    '{"status":"ready"}'
                    if suite == "canary"
                    else "print(int(input())+1)"
                )
                if suite == "holdout" and (
                    role == "stock" or role == "current" and self.sequence == 1
                ):
                    answer = "print(0)"
                if role == "candidate" and suite == "canary" and self.sequence == 2:
                    answer = "{}"
                passed = verify(task, answer)
                rows.extend(
                    dict(
                        suite=suite,
                        task_id=task["task_id"],
                        task_sha256=digest(task),
                        seed=s,
                        tokens=len(answer),
                        passed=passed,
                    )
                    for s in seeds
                )
            report["arms"][role] = dict(
                base_sha256=base,
                overlay_sha256=file_sha256(weight) if weight else None,
                passes=2 if weight else 1,
                decoding=protocol,
                results=rows,
            )
        return gate(self.config, self.hw, current, candidate, folder, evidence=report)[
            "verdict"
        ]


def rehearsal(config, hw, output):
    if output is None:
        output = Path(tempfile.mkdtemp(prefix="gampo-night-dry-"))
    else:
        output.mkdir(parents=True, exist_ok=False)
    output = output.resolve()
    paths = {
        k: str(output / name)
        for k, name in (
            ("runs_dir", "runs"),
            ("daily_logs_dir", "logs"),
            ("archive_dir", "archive"),
            ("active_overlay", "active.safetensors"),
            ("replay_anchor", "anchor.jsonl"),
            ("canary_suite", "canary.jsonl"),
            ("holdout_suite", "holdout.jsonl"),
        )
    }
    paths["ledger_bin"] = config["paths"]["ledger_bin"]
    config = dict(config, paths=paths)
    original = output / "initial.safetensors"
    save_file({"fixture": torch.tensor([0])}, original)
    Path(paths["active_overlay"]).symlink_to(original)
    Path(paths["daily_logs_dir"]).mkdir()
    day = date(2026, 1, 5)
    hold = dict(
        task_id="hold",
        prompt="Add one to the input integer.",
        verifier_type="python_stdio",
        cases=[dict(stdin="3\n", stdout="4\n"), dict(stdin="8\n", stdout="9\n")],
    )
    schema = dict(
        type="object",
        properties=dict(status={"const": "ready"}),
        required=["status"],
        additionalProperties=False,
    )
    write_jsonl(paths["holdout_suite"], [hold])
    write_jsonl(
        paths["canary_suite"],
        [
            dict(
                task_id="canary",
                prompt="Report readiness as JSON.",
                verifier_type="json_schema",
                schema=schema,
            )
        ],
    )
    train = dict(
        task_id="train",
        prompt="Double x.",
        verifier_type="python_integer_expression",
        cases=[[2, 4]],
    )
    write_jsonl(
        Path(paths["daily_logs_dir"]) / (day.isoformat() + ".jsonl"),
        [
            dict(train, passed=False, response="x"),
            dict(train, passed=True, response="2*x"),
            dict(hold, passed=False),
        ],
    )
    write_jsonl(paths["replay_anchor"], [dict(text="Reply with a JSON object.\n{}")])
    jobs = FixtureNight(config, hw)
    first = night(config, day, jobs)
    second = night(config, day, jobs)
    if (first["verdict"], second["verdict"]) != ("promote", "retain") or not (
        first["candidate_sha256"]
        == first["active_after"]
        == second["active_before"]
        == second["active_after"]
        and second["active_after"] != second["candidate_sha256"]
        and Path(second["candidate"]).is_file()
        and jobs.events == ["stop", "train", "gate", "ready"] * 2
    ):
        raise RuntimeError("dry-run lifecycle or rollback mismatch")
    return dict(
        dry_run=True,
        directory=str(output),
        service_events=jobs.events,
        promote=first,
        rollback=second,
    )
