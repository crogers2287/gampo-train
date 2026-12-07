"""Serve a read-only live scoreboard for the registered 20-question test."""

import argparse
import json
import re
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from time import time

HERE = Path(__file__).resolve().parent


def read(path):
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def failure_reason(trial):
    if trial.get("exit_status") == "TimeExceeded":
        return "Time limit reached"
    if trial.get("exit_status") == "RepeatedOutput":
        return "Repeated output"
    if trial.get("exit_status") == "OperatorInterrupted":
        return "Stopped by operator"
    if trial["passed"]:
        return None
    if trial.get("suite") == "terminal":
        report = trial.get("verifier", "")
        if re.search(r"(?m)^/app/[^\n:]+\.c:\d+:\d+: (?:fatal )?error:", report):
            return "C compilation failed"
        missing = re.search(
            r"(?m)^E\s+FileNotFoundError: \[Errno 2\] No such file or directory: '(/app/[\w./-]{1,120})'$",
            report,
        )
        if missing:
            return f"Grader could not find {missing[1]}"
    if trial.get("parsed") is False:
        final = re.findall(
            r"(?im)^\s*(?:final(?: answer)?|answer)\s*[:=]\s*(-?\d+)\s*[.!]?\s*$",
            trial.get("text", ""),
        )
        if final and (len(final[-1]) > 3 or final[-1].startswith("-")):
            return f"{final[-1][:24]} · outside 000–999"
        return "Token limit" if trial.get("hit_cap") else "No final number"
    return "Wrong number" if trial.get("parsed") is True else "Task checks failed"


def scoreboard(out):
    rules = read(HERE / "quick20.json")
    tasks = [q["id"] for q in rules["aime"]] + list(rules["terminal"])
    config = read(out / "sampling.json")
    tasks = config.get("tasks", tasks)
    arms = []
    for key, spec in rules["arms"].items():
        if key not in config.get("arms", rules["arms"]):
            continue
        folder = out / key
        state = read(folder / "activity.json")
        phase = state.get("phase", "queued")
        if (
            phase in {"running", "loading", "restoring", "grading"}
            and not Path(f"/proc/{state.get('pid', 0)}").exists()
        ):
            phase = "paused"
        if phase == "loading":
            log = folder / (key + "-backend.log")
            if log.is_file():
                with log.open("rb") as stream:
                    stream.seek(max(0, log.stat().st_size - 8192))
                    for line in stream.read().decode(errors="replace").splitlines():
                        if line.startswith("QUICK20 "):
                            phase = line.removeprefix("QUICK20 ")[:110]
        if phase == "queued" and spec["passes"] == 3:
            phase = "Runs questions missed by one or two passes"
        scores = {}
        for task in tasks:
            trial = read(folder / (task + ".json"))
            if type(trial.get("passed")) is bool or trial.get("exit_status") == "OperatorInterrupted":
                timing = read(folder / (task + ".timing.json"))
                scores[task] = dict(
                    usage=trial.get("usage") or read(folder / (task + ".tokens.json")),
                    seconds=timing.get("seconds"),
                    grading_seconds=timing.get("grading_seconds"),
                    output_rate=timing.get("output_rate"),
                    passed=trial["passed"],
                    tokens=trial["tokens"],
                    turns=trial["turns"],
                    limit=trial["hit_cap"],
                    reason=failure_reason(trial),
                    repetition=trial.get("repetition"),
                    parsed=trial.get("parsed"),
                    finished=(folder / (task + ".json")).stat().st_mtime,
                )
        current = state.get("task")
        active_timing = (
            read(folder / (current + ".timing.json")) if current in tasks else {}
        )
        arms.append(
            dict(
                passes=spec["passes"],
                device="Randy" if spec["passes"] == 1 else "tenspeed",
                phase=phase,
                task=state.get("task"),
                since=active_timing.get("started", state.get("time")),
                tokens=state.get("tokens"),
                output_rate=state.get("output_rate"),
                refill_tokens=state.get("refill_tokens") if phase == "running" else None,
                scores=scores,
            )
        )
    scores_by_pass = {arm["passes"]: arm["scores"] for arm in arms}
    first, second = scores_by_pass.get(1, {}), scores_by_pass.get(2, {})
    skipped = [
        i
        for i in tasks
        if first.get(i, {}).get("passed") is True
        and second.get(i, {}).get("passed") is True
    ]
    eligible = [
        i
        for i in tasks
        if any(i in scores and scores[i]["passed"] is not True for scores in (first, second))
    ]
    return dict(
        tasks=tasks,
        arms=arms,
        stopped_at=read(out / "stopped.json").get("time"),
        run_config=config,
        now=time(),
        question_tokens=read(HERE / "quick20_question_tokens.json"),
        eligible=eligible if len(arms) == 3 else [],
        skipped=skipped,
        undecided=len(tasks) - len(skipped) - len(eligible) if len(arms) == 3 else 0,
    )


class Handler(BaseHTTPRequestHandler):
    def __init__(self, *args, out, sampling_replays=(), **kwargs):
        self.out = out
        self.sampling_replays = sampling_replays
        super().__init__(*args, **kwargs)

    def do_GET(self):
        path = self.path.partition("?")[0]
        if path == "/":
            data = (HERE / "quick20_watch.html").read_bytes()
            mime = "text/html; charset=utf-8"
        elif path == "/api/status":
            status = scoreboard(self.out)
            if self.sampling_replays:
                status["sampling_replays"] = [scoreboard(path) for path in self.sampling_replays]
                status["history_replay"] = status["sampling_replays"][0]
            data = json.dumps(status, allow_nan=False).encode()
            mime = "application/json"
        else:
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.end_headers()
        try:
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def log_message(self, *args):
        pass


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--bind", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--sampling-replay", "--history-replay", action="append", default=[], type=Path,
                   help="Show a separate sampling replay beside the original grades. Repeat for additional runs.")
    args = p.parse_args()
    ThreadingHTTPServer(
        (args.bind, args.port), partial(Handler, out=args.out, sampling_replays=args.sampling_replay)
    ).serve_forever()
