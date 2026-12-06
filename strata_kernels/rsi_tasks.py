"""JSONL inputs, stable task identities and verifier-safe curation for a nightly run."""

from collections import defaultdict
from datetime import date, timedelta
import hashlib
import json
from pathlib import Path

CHECK_FIELDS = {
    "lcb_python": ("source",),
    "python_stdio": ("cases",),
    "python_integer_expression": ("cases",),
    "json_value": ("expected",),
    "json_schema": ("schema",),
    "exact_text": ("expected",),
    "repo_patch": ("repo_key", "revision", "test_command"),
}


def digest(value):
    raw = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )
    return hashlib.sha256(raw.encode()).hexdigest()


def read_jsonl(file):
    with Path(file).open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def write_jsonl(file, rows):
    with Path(file).open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")


def normalized(text):
    return " ".join(text.split())


def task_record(row):
    kind = row["verifier_type"]
    keys = CHECK_FIELDS.get(kind)
    if keys is None:
        raise ValueError(f"unsupported verifier {kind!r}")
    out = {k: row[k] for k in ("task_id", "prompt", "verifier_type", *keys)}
    if not all(
        isinstance(out[k], str) and out[k].strip() for k in ("task_id", "prompt")
    ):
        raise ValueError("empty task identity or prompt")
    if "cases" in out and (not isinstance(out["cases"], list) or not out["cases"]):
        raise ValueError("no verifier cases")
    for k in ("stop", "response_format", "function_name", "output_comparison", "chat"):
        if k in row:
            out[k] = row[k]
    return out


def curate(config, day, rlvr_file, replay_file):
    paths = config["paths"]
    hold = [
        r for key in ("holdout_suite", "canary_suite") for r in read_jsonl(paths[key])
    ]
    locked_ids = {r["task_id"] for r in hold}
    locked_text = {normalized(r["prompt"]) for r in hold}

    def locked(r):
        content = normalized(r.get("prompt", r.get("text", "")))
        return r.get("task_id") in locked_ids or any(
            s and s in content for s in locked_text
        )

    catalog = (
        {r["task_id"]: task_record(r) for r in read_jsonl(paths["task_catalog"])}
        if paths.get("task_catalog")
        else {}
    )
    source = Path(paths["daily_logs_dir"]) / (day.isoformat() + ".jsonl")
    groups = defaultdict(list)
    dropped = 0
    if source.exists():
        for row in read_jsonl(source):
            if row.get("verifier_type", "none") == "none" or locked(row):
                dropped += 1
                continue
            groups[row["task_id"]].append(row)
    tasks, wins = [], []
    for task_id, events in sorted(groups.items()):
        task = None
        for row in events:
            if row["verifier_type"] != "user_correction":
                if task_id in catalog:
                    candidate = catalog[task_id]
                    if normalized(row["prompt"]) != normalized(candidate["prompt"]):
                        raise ValueError(f"catalog prompt mismatch for {task_id}")
                else:
                    candidate = task_record(row)
                if task is not None and task != candidate:
                    raise ValueError(f"inconsistent verifier for {task_id}")
                task = candidate
            correction = row.get("user_correction")
            response = (
                correction
                if isinstance(correction, str) and correction.strip()
                else row.get("response")
                if row.get("passed") is True
                and row["verifier_type"] != "user_correction"
                else None
            )
            if isinstance(response, str) and response.strip():
                wins.append(
                    dict(task_id=task_id, prompt=row["prompt"], response=response)
                )
        if task is not None and (
            len(events) > 1
            or any(
                r.get("passed") is False
                or r.get("retries", 0) > 0
                or r.get("attempts", 1) > 1
                for r in events
            )
        ):
            tasks.append(task)
    wins = list({(r["prompt"], r["response"]): r for r in wins}.values())
    anchors = [r for r in read_jsonl(paths["replay_anchor"]) if not locked(r)]
    if tasks and not anchors:
        raise ValueError("no eligible static replay examples")
    replay = []
    if wins and anchors:
        # Three verified examples per static example, including very small daily pools.
        groups_of_three = (len(wins) + 2) // 3
        offset = int(digest(day.isoformat())[:8], 16) % len(anchors)
        for i in range(groups_of_three):
            replay.extend(wins[(3 * i + j) % len(wins)] for j in range(3))
            replay.append(anchors[(offset + i) % len(anchors)])
        anchor_count = groups_of_three
    elif wins:
        replay = wins
        anchor_count = 0
    else:
        replay = anchors
        anchor_count = len(anchors)
    write_jsonl(rlvr_file, tasks)
    write_jsonl(replay_file, replay)
    return dict(
        day=day.isoformat(),
        tasks=len(tasks),
        replay=len(replay),
        static_examples=anchor_count,
        verified_examples=len(wins),
        excluded_rows=dropped,
        source_exists=source.exists(),
    )


def previous_day():
    return date.today() - timedelta(days=1)
