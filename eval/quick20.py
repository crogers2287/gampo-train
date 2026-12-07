"""Run the registered 16 AIME and four Terminal-Bench tasks on base and bare-loop Qwen4."""

import argparse
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from eval.quick20_terminal import run as terminal_trial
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


@contextmanager
def backend(command, arm, folder, rules):
    with (folder / (arm + "-backend.log")).open("a") as err:
        proc = subprocess.Popen(
            [*command, arm],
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

            def ask(messages, limit):
                write(dict(messages=messages, limit=limit))
                return receive()

            stamp = receive()
            if (
                stamp["arm"],
                stamp["passes"],
                stamp["base"],
                stamp["overlay"],
                stamp["protocol"],
            ) != (
                arm,
                1 if arm == "base" else 2,
                rules["base_sha256"],
                None,
                file_sha256(PROTOCOL),
            ):
                raise ValueError("backend identity mismatch")
            dest = folder / "generation.json"
            if dest.exists() and json.loads(dest.read_text()) != stamp:
                raise ValueError("backend changed during resume")
            atomic(dest, stamp)
            yield ask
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


def run(args):
    from eval.quick20_mini import AnswerSheet, run_agent

    rules = json.loads(PROTOCOL.read_text())
    if file_sha256(args.aime) != rules["aime_sha256"]:
        raise ValueError("AIME dataset mismatch")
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
    command = json.loads(args.backend.read_text())
    if not isinstance(command, list) or not all(isinstance(x, str) for x in command):
        raise ValueError(
            "backend command must be an argv array ending before the arm name"
        )
    results = {}
    for arm in rules["arms"]:
        folder = args.out / arm
        folder.mkdir(parents=True, exist_ok=True)
        with backend(command, arm, folder, rules) as ask:
            for item in rules["aime"]:
                task_id = item["id"]
                path = folder / (task_id + ".json")
                if path.exists():
                    continue
                record = data[item["row"]]
                if (
                    hashlib.sha256(record["problem"].encode()).hexdigest()
                    != item["problem_sha256"]
                ):
                    raise ValueError("AIME question changed")
                prompt = (
                    record["problem"]
                    + "\n\nSolve the problem. You may show your work. "
                    "End with a separate line in the form Final: NNN, with your three-digit answer."
                )
                response = run_agent(
                    prompt, ask, rules, AnswerSheet(), folder / (task_id + ".traj.json")
                )
                response.update(id=task_id, suite="aime")
                atomic(path, response)
                print(arm, task_id, "saved", flush=True)
            for task in rules["terminal"]:
                path = folder / (task + ".json")
                if path.exists():
                    continue
                trace = folder / (task + ".traj.json")
                trial = terminal_trial(
                    task, rules, args.terminal, args.python, args.pytest, ask, trace
                )
                atomic(path, dict(id=task, suite="terminal", **trial))
                print(arm, task, "saved", flush=True)
        rows = []
        for item in rules["aime"]:
            response = json.loads((folder / (item["id"] + ".json")).read_text())
            guess = final_integer(response["text"])
            rows.append(
                dict(
                    id=item["id"],
                    suite="aime",
                    passed=guess == data[item["row"]]["answer"],
                    parsed=guess is not None,
                    tokens=response["tokens"],
                    hit_cap=response["hit_cap"],
                )
            )
        for task in rules["terminal"]:
            trial = json.loads((folder / (task + ".json")).read_text())
            rows.append(
                {
                    k: trial[k]
                    for k in ("id", "suite", "passed", "tokens", "hit_cap", "turns")
                }
            )
        results[arm] = dict(
            rows=rows,
            stamp=json.loads((folder / "generation.json").read_text()),
            vram=json.loads((folder / "peak.json").read_text()),
        )
    a, b = (results[r] for r in rules["arms"])
    if (
        a["stamp"]["engine"] != b["stamp"]["engine"]
        or a["vram"]["devices"] != b["vram"]["devices"]
    ):
        raise ValueError("both arms require the same engine and GPU pair")
    counts = {
        r: {
            k: sum(row["passed"] for row in arm["rows"] if row["suite"] == k)
            for k in ("aime", "terminal")
        }
        for r, arm in results.items()
    }
    paired = list(zip(a["rows"], b["rows"], strict=True))
    assert all(x["id"] == y["id"] for x, y in paired) and len(paired) == 20
    swings = {
        role: [
            x["id"] for x, y in paired if x["passed"] == base and y["passed"] != base
        ]
        for role, base in (("base_only", True), ("loop_only", False))
    }
    atomic(args.out / "result.json", dict(counts=counts, changes=swings, arms=results))
    print(json.dumps(counts, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ["backend", "aime", "terminal", "python", "pytest", "out"]:
        p.add_argument("--" + field, type=Path, required=True)
    run(p.parse_args())
