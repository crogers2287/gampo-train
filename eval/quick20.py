"""Run the registered 16 AIME and four Terminal-Bench tasks on base and bare-loop Qwen4."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
import fcntl
import hashlib
import json
from pathlib import Path
import re
import subprocess
import os
import time
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from eval.quick20_terminal import run as terminal_trial
from eval.quick20_repetition import CONSECUTIVE_POLICY, GUARD_POLICY, apply_penalty_overrides, first_stream_repetition
from eval.run_3arm_eval import atomic
from strata_kernels.basalt_pin import file_sha256

PROTOCOL = ROOT / "eval/quick20.json"


def final_integer(answer):
    text = answer.rsplit("</think>", 1)[-1].strip()
    marked = re.findall(
        r"(?im)^\s*(?:final(?: answer)?|answer)\s*[:=]\s*\$?(?:\\boxed\{)?([0-9]{1,3})\}?\$?\s*[.!]?\s*$",
        text,
    )
    if marked:
        return int(marked[-1])
    tail = re.search(
        r"(?:\\boxed\{(\d{1,3})\}\$?|(?:^|\n)\s*(\d{1,3}))\s*[.!]?\s*$", text
    )
    return int(tail[1] or tail[2]) if tail else None


def verify_trajectory(folder, trial, rules):
    path = folder / (trial["id"] + ".traj.json")
    trace = json.loads(path.read_text())
    info = trace["info"]
    config = info["config"]
    environment = (
        "answer-sheet"
        if trial["suite"] == "aime"
        else "minisweagent.environments.docker.DockerEnvironment"
    )
    manual_repeat = trial.get("exit_status") == "RepeatedOutput" and trial.get("operator_stopped") is True
    if trial.get("exit_status") == "OperatorInterrupted" or manual_repeat:
        stream = folder / (trial["id"] + ".stream.jsonl")
        with stream.open() as events:
            last = None
            for line in events:
                last = line
        final_chunk = json.loads(last) if last else {}
        if (
            trial["passed"] is not (False if manual_repeat else None) or trial["text"] is not None
            or config["agent_type"] != "minisweagent.agents.default.DefaultAgent"
            or config["environment_type"] != environment
            or info["mini_version"] != rules["harness_version"]
            or trial["harness_version"] != info["mini_version"]
            or file_sha256(path) != trial["trajectory_sha256"]
            or file_sha256(stream) != trial["stream_sha256"]
            or file_sha256(folder / "generation.json") != trial["generation_sha256"]
            or trial["tokens"] != final_chunk["prior_tokens"] + final_chunk["emitted"]
        ):
            raise ValueError(f"interrupted attempt differs from its saved evidence: {path}")
        if manual_repeat and (not trial.get("repetition") or first_stream_repetition(stream, trial["repetition"]["policy"]) != trial["repetition"]):
            raise ValueError(f"repetition differs from the saved stream: {stream}")
        return {k: trial[k] for k in ("trajectory_sha256", "stream_sha256", "exit_status")}
    if (
        config["agent_type"] != "minisweagent.agents.default.DefaultAgent"
        or config["environment_type"] != environment
        or info["mini_version"] != rules["harness_version"]
        or trial["harness_version"] != info["mini_version"]
        or info["model_stats"]["api_calls"] != trial["turns"]
        or info["emitted_tokens"] != trial["tokens"]
        or info["exit_status"] != trial["exit_status"]
        or info["submission"] != trial["text"]
        or trace["messages"][-1]["role"] != "exit"
    ):
        raise ValueError(f"mini-SWE-agent trajectory differs from saved trial: {path}")
    if trial.get("exit_status") == "RepeatedOutput":
        if not trial.get("repetition") or trace["messages"][-1]["extra"].get("repetition") != trial["repetition"]:
            raise ValueError(f"missing repetition evidence: {path}")
        stream = folder / (trial["id"] + ".stream.jsonl")
        if stream.exists() and first_stream_repetition(stream, trial["repetition"].get("policy", GUARD_POLICY)) != trial["repetition"]:
            raise ValueError(f"repetition differs from the saved stream: {stream}")
    if trial.get("exit_status") == "TimeExceeded" and (
        trial["text"] != "" or config["agent"]["wall_time_limit_seconds"] != rules["problem_time_limit_seconds"]
    ):
        raise ValueError(f"timeout differs from the registered problem deadline: {path}")
    return dict(trajectory_sha256=file_sha256(path), exit_status=info["exit_status"])


@contextmanager
def backend(command, arm, folder, rules, mode, observe=False, penalty_last_n=None):
    with (folder / (arm + "-backend.log")).open("a") as err:
        options = [] if penalty_last_n is None else ["--penalty-last-n", str(penalty_last_n)]
        sampling = rules["sampling_profiles"][mode]
        if "frequency_penalty" in sampling:
            options.extend(["--frequency-penalty", str(sampling["frequency_penalty"])])
        proc = subprocess.Popen(
            [*command, arm, "--mode", mode, *options],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=err,
            text=True,
            bufsize=1,
        )
        try:

            def receive():
                line = proc.stdout.readline()
                if not line:
                    raise RuntimeError(f"{arm} backend exited; see {err.name}")
                return json.loads(line)

            def write(req):
                proc.stdin.write(json.dumps(req) + "\n")
                proc.stdin.flush()

            reload_needed = False

            def ready():
                nonlocal reload_needed
                if reload_needed:
                    activity(folder, "loading")
                    write("reload")
                    if receive() != {"ready": True}:
                        raise RuntimeError("backend did not reload after the deadline")
                    reload_needed = False

            def ask(messages, prior_tokens, deadline):
                nonlocal reload_needed
                write(dict(messages=messages, observe=observe,
                           remaining_seconds=max(0, deadline - time.monotonic())))
                state = json.loads((folder / "activity.json").read_text())
                first_chunk = None
                while True:
                    answer = receive()
                    if "emitted" not in answer:
                        reload_needed = answer.get("reload_needed", False)
                        return answer
                    now = time.time()
                    count = answer["emitted"]
                    if "refill_tokens" in answer:
                        atomic(folder / "activity.json", state | dict(
                            tokens=prior_tokens + count,
                            refill_tokens=answer["refill_tokens"],
                            output_rate=None,
                        ))
                        continue
                    if first_chunk is None:
                        first_chunk = (now, count)
                    elif now > first_chunk[0]:
                        state["output_rate"] = (count - first_chunk[1]) / (now - first_chunk[0])
                    if "excerpt" in answer:
                        path = folder / (state["task"] + ".stream.jsonl")
                        with path.open("a") as log:
                            print(json.dumps(dict(time=now, prior_tokens=prior_tokens, **answer)), file=log)
                    atomic(
                        folder / "activity.json",
                        state | dict(tokens=prior_tokens + answer["emitted"]),
                    )

            stamp = receive()
            if (
                stamp["arm"],
                stamp["passes"],
                stamp["base"],
                stamp["overlay"],
                stamp["protocol"],
                stamp["mode"],
                stamp["sampling"],
                stamp["penalty_last_n"],
                stamp["context"],
                stamp["seed"],
            ) != (
                arm,
                rules["arms"][arm]["passes"],
                rules["base_sha256"],
                None,
                file_sha256(PROTOCOL),
                mode,
                rules["sampling_profiles"][mode],
                rules["penalty_last_n"],
                rules["context_by_hardware"][rules["arms"][arm]["hardware"]],
                rules["seed"],
            ):
                raise ValueError("backend identity mismatch")
            dest = folder / "generation.json"
            if dest.exists() and json.loads(dest.read_text()) != stamp:
                raise ValueError("backend changed during resume")
            atomic(dest, stamp)
            yield ask, ready
            write("quit")
            atomic(folder / "peak.json", receive()["vram"])
            # A remote backend can restore its normal inference service on exit.
            if proc.wait(timeout=1500):
                raise RuntimeError("backend did not exit cleanly")
        finally:
            proc.stdin.close()
            proc.stdout.close()
            if proc.poll() is None:
                proc.terminate()
                proc.wait(timeout=60)


def activity(folder, phase, task=None):
    when = time.time()
    atomic(
        folder / "activity.json",
        dict(phase=phase, task=task, time=when, pid=os.getpid()),
    )
    return when


def run_arm(arm, command, args, rules, data, ids):
    from eval.quick20_mini import AnswerSheet, run_agent

    folder = args.out / arm
    questions = {q["id"]: q for q in rules["aime"]}
    done = (folder / "peak.json").is_file() and all(
        (folder / (i + ".json")).is_file() for i in ids
    )
    rows = []
    activity(folder, "loading")
    observe = bool(getattr(args, "paired_aime", None) or getattr(args, "trace_output", False))
    session = nullcontext((None, None)) if done else backend(
        command, arm, folder, rules, args.mode, observe, getattr(args, "penalty_last_n", None)
    )
    with session as (ask, ready):
        for task in ids:
            dest = folder / (task + ".json")
            trace = folder / (task + ".traj.json")
            math = task in questions
            record = data[questions[task]["row"]] if math else None
            timing_file = folder / (task + ".timing.json")
            fresh = not dest.exists()
            if not fresh:
                trial = json.loads(dest.read_text())
            else:
                ready()
                if observe:
                    (folder / (task + ".stream.jsonl")).write_text("")
                deadline = time.monotonic() + rules["problem_time_limit_seconds"]
                times = dict(started=activity(folder, "running", task))
                atomic(timing_file, times)
                if math:
                    if (
                        hashlib.sha256(record["problem"].encode()).hexdigest()
                        != questions[task]["problem_sha256"]
                    ):
                        raise ValueError("AIME question changed")
                    prompt = record["problem"] + (
                        "\n\nSolve the problem. You may show your work. "
                        "End with a separate line in the form Final: NNN, with your three-digit answer."
                    )
                    trial = run_agent(prompt, ask, rules, AnswerSheet(), trace, deadline=deadline)
                else:

                    def start_grading():
                        times["grading_started"] = activity(folder, "grading", task)
                        atomic(timing_file, times)

                    trial = terminal_trial(
                        task,
                        rules,
                        args.terminal,
                        args.python,
                        args.pytest,
                        ask,
                        trace,
                        deadline=deadline,
                        on_grade=start_grading,
                    )
                trial.update(id=task, suite="aime" if math else "terminal")
            evidence = verify_trajectory(folder, trial, rules)
            interrupted = trial["exit_status"] == "OperatorInterrupted"
            repeated = trial["exit_status"] == "RepeatedOutput"
            timed_out = trial["exit_status"] == "TimeExceeded"
            if repeated or timed_out:
                trial["passed"] = False
            elif math and not interrupted:
                guess = final_integer(trial["text"])
                trial.update(passed=guess == record["answer"], parsed=guess is not None)
            if trial.get("id") != task or (not interrupted and type(trial.get("passed")) is not bool):
                raise ValueError("invalid saved trial")
            if fresh:
                atomic(dest, trial)
                if math:
                    rate = json.loads((folder / "activity.json").read_text()).get("output_rate")
                    if rate is not None:
                        times["output_rate"] = rate
                times["finished"] = dest.stat().st_mtime
                times["seconds"] = times["finished"] - times["started"]
                if "grading_started" in times:
                    times["grading_seconds"] = (
                        times["finished"] - times["grading_started"]
                    )
                atomic(timing_file, times)
            row = {
                k: trial[k]
                for k in ("id", "suite", "tokens", "hit_cap", "passed", "turns")
            }
            if timing_file.exists():
                times = json.loads(timing_file.read_text())
                row.update(
                    {k: times[k] for k in ("seconds", "grading_seconds", "output_rate") if k in times}
                )
            usage_file = folder / (task + ".tokens.json")
            if "usage" in trial:
                row["usage"] = trial["usage"]
            elif usage_file.exists():
                row["usage"] = json.loads(usage_file.read_text())
            if (
                "usage" in row
                and sum(row["usage"][k] for k in ("regular", "thinking", "control"))
                != row["tokens"]
            ):
                raise ValueError("output token counters do not add up")
            row["windows"] = trial["windows"]
            if repeated:
                row["repetition"] = trial["repetition"]
            elif math and not interrupted and not timed_out:
                row["parsed"] = trial["parsed"]
            rows.append(row | evidence)
            verdict = "UNFINISHED" if interrupted else ("PASS" if trial["passed"] else "FAIL")
            print(arm, task, verdict, flush=True)
        activity(folder, "restoring")
    stamp = json.loads((folder / "generation.json").read_text())
    if (
        stamp["protocol"] != file_sha256(PROTOCOL)
        or stamp["hardware"] != rules["arms"][arm]["hardware"]
        or stamp["mode"] != args.mode
        or stamp["sampling"] != rules["sampling_profiles"][args.mode]
        or stamp["penalty_last_n"] != rules["penalty_last_n"]
    ):
        raise ValueError("arm provenance differs from registered protocol")
    activity(folder, "done")
    return dict(
        rows=rows, stamp=stamp, vram=json.loads((folder / "peak.json").read_text())
    )


def third_pass_selection(ids, first, second):
    if any([row["id"] for row in rows] != ids for rows in (first, second)):
        raise ValueError("first and second scores are incomplete or out of order")
    passed_both = {
        a["id"]
        for a, b in zip(first, second, strict=True)
        if a["passed"] and b["passed"]
    }
    return dict(
        rule=("missed_or_unfinished_one_or_two" if any(
            row["passed"] is None for rows in (first, second) for row in rows
        ) else "failed_one_or_two"),
        eligible=[i for i in ids if i not in passed_both],
        skipped=[i for i in ids if i in passed_both],
    )


def run(args):
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / "run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError("another driver is using this output directory") from exc
        run_registered(args)


def record_repetition_policy(out):
    path = out / "repeat-rule.json"
    previous = json.loads(path.read_text()) if path.exists() else None
    if previous == CONSECUTIVE_POLICY:
        # Upgrade a running board only if its saved natural grades still stand.
        for timing in out.glob("*/*.timing.json"):
            trial_path = timing.with_name(timing.name.removesuffix(".timing.json") + ".json")
            if not trial_path.exists():
                continue
            trial = json.loads(trial_path.read_text())
            if trial.get("exit_status") in {"RepeatedOutput", "OperatorInterrupted"}:
                continue
            stream = trial_path.with_suffix(".stream.jsonl")
            if not stream.is_file() or first_stream_repetition(stream):
                raise ValueError(f"cannot verify the existing grade under the new repetition rule: {trial_path}")
    elif previous is not None and previous != GUARD_POLICY:
        raise ValueError("different repetition rule in this results directory")
    atomic(path, GUARD_POLICY)


def run_registered(args):
    rules = json.loads(PROTOCOL.read_text())
    apply_penalty_overrides(rules, args)
    run_config = dict(
        mode=args.mode, sampling=rules["sampling_profiles"][args.mode],
        penalty_last_n=rules["penalty_last_n"], protocol=file_sha256(PROTOCOL),
        problem_time_limit_seconds=rules["problem_time_limit_seconds"],
    )
    paired = getattr(args, "paired_aime", None)
    include_third = getattr(args, "include_third_pass", False)
    if not include_third:
        run_config["arms"] = ["base", "bare_loop"]
    if paired:
        if len(set(paired)) != len(paired) or not set(paired) <= {q["id"] for q in rules["aime"]}:
            raise ValueError("choose unique registered AIME questions")
        run_config["tasks"] = paired
    config_file = args.out / "sampling.json"
    if config_file.exists():
        if json.loads(config_file.read_text()) != run_config:
            raise ValueError("different sampling configuration; choose a fresh output directory")
    elif any(args.out.glob("*/*.json")):
        raise ValueError("output directory already contains trials without a sampling configuration")
    atomic(config_file, run_config)
    record_repetition_policy(args.out)
    if file_sha256(args.aime) != rules["aime_sha256"]:
        raise ValueError("AIME dataset mismatch")
    if not paired:
        if any(getattr(args, key) is None for key in ("terminal", "python", "pytest")):
            raise ValueError("the full suite requires --terminal, --python, and --pytest")
        if (
            subprocess.check_output(
                ["git", "-C", args.terminal, "rev-parse", "HEAD"], text=True
            ).strip()
            != rules["terminal_revision"]
        ):
            raise ValueError("Terminal-Bench revision mismatch")
        subprocess.run(
            [
                "git",
                "-C",
                args.terminal,
                "diff",
                "--exit-code",
                "HEAD",
                "--",
                *rules["terminal"],
            ],
            check=True,
        )
    data = {r["id"]: r for r in map(json.loads, args.aime.read_text().splitlines())}
    commands = json.loads(args.backend.read_text())
    profiles = {v["hardware"] for v in rules["arms"].values()}
    if set(commands) != profiles or any(
        not isinstance(cmd, list) or not cmd or not all(isinstance(x, str) for x in cmd)
        for cmd in commands.values()
    ):
        raise ValueError(
            "expected one backend argument array per registered hardware profile"
        )

    def evaluate(arm, ids):
        folder = args.out / arm
        folder.mkdir(parents=True, exist_ok=True)
        try:
            if not ids:
                activity(folder, "done")
                return dict(rows=[], stamp=None, vram=None)
            return run_arm(
                arm, commands[rules["arms"][arm]["hardware"]], args, rules, data, ids
            )
        except BaseException:
            activity(folder, "error")
            raise

    ids = paired or [q["id"] for q in rules["aime"]] + list(rules["terminal"])
    results = {}
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs = {arm: pool.submit(evaluate, arm, ids) for arm in ("base", "bare_loop")}
        for arm, job in jobs.items():
            results[arm] = job.result()
    first, second = results["base"], results["bare_loop"]
    selection = None
    if include_third:
        selection = third_pass_selection(ids, first["rows"], second["rows"])
        selection_file = args.out / "third-pass-selection.json"
        if selection_file.exists() and json.loads(selection_file.read_text()) != selection:
            raise ValueError(
                "third-pass selection differs from persisted first and second results"
            )
        atomic(selection_file, selection)
        third = evaluate("bare_loop_3", selection["eligible"])
        results["bare_loop_3"] = third
    tested = [x for x in results.values() if x["rows"]]
    if len({x["stamp"]["engine"] for x in tested}) != 1:
        raise ValueError("the compared arms require the same diagnostic executable")
    if include_third and third["rows"] and second["vram"]["devices"] != third["vram"]["devices"]:
        raise ValueError("two and three passes must share the same GPU pair")
    controls = [v["stamp"]["stock_control"] for v in tested]
    cross_error = max(
        abs(a - b)
        for ctrl in controls
        for a, b in zip(ctrl["lp"], controls[0]["lp"], strict=True)
    )
    if (
        any(ctrl["ids"] != controls[0]["ids"] for ctrl in controls)
        or cross_error > 0.0001
    ):
        raise ValueError("stock practice output differs between GPU pairs")
    counts = {
        r: {
            k: sum(row["passed"] is True for row in arm["rows"] if row["suite"] == k)
            for k in ("aime", "terminal")
        }
        for r, arm in results.items()
    }
    swings = {}
    comparisons = [("one_to_two", first, second)]
    if include_third:
        comparisons.append(("two_to_three", second, third))
    for name, old, new in comparisons:
        expected = ids if name == "one_to_two" else selection["eligible"]
        old_rows = {row["id"]: row for row in old["rows"]}
        pairs = [(old_rows[i], b) for i, b in zip(expected, new["rows"], strict=True)]
        if any(a["id"] != b["id"] for a, b in pairs):
            raise ValueError("question identities differ between arms")
        swings[name] = {
            label: [
                a["id"]
                for a, b in pairs
                if a["passed"] is before and b["passed"] is (not before)
            ]
            for label, before in (("gained", False), ("lost", True))
        }
    harness = dict(name=rules["harness"], version=rules["harness_version"])
    atomic(
        args.out / "result.json",
        dict(
            harness=harness,
            repetition_guard=GUARD_POLICY,
            counts=counts,
            changes=swings,
            third_pass_selection=selection,
            arms=results,
            stock_cross_rig_max_error=cross_error,
        ),
    )
    print(json.dumps(counts, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ["backend", "aime", "out"]:
        p.add_argument("--" + field, type=Path, required=True)
    for field in ["terminal", "python", "pytest"]:
        p.add_argument("--" + field, type=Path)
    p.add_argument("--trace-output", action="store_true", help="Save timestamped model output as each answer is generated")
    p.add_argument("--penalty-last-n", type=int, help="Override the token history used for sampling penalties on all arms")
    p.add_argument("--frequency-penalty", type=float, help="Change the per-occurrence penalty in a separate sampling experiment")
    scope = p.add_mutually_exclusive_group()
    scope.add_argument("--paired-aime", nargs="+", metavar="ID", help="Replay only these registered AIME questions on one and two passes, with live output logs")
    scope.add_argument("--include-third-pass", action="store_true", help="Also evaluate three passes on questions missed by either of the first two versions")
    p.add_argument("--mode", choices=["non-thinking", "thinking"], default="non-thinking")
    run(p.parse_args())
