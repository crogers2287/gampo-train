"""Freeze the v6 Hard split and resolve one pinned task's tests at judging time."""

import argparse
import base64
import hashlib
import json
import os
from pathlib import Path
import pickletools
import zlib

REVISION = "0fe84c3912ea0c4d4a78037083943e8f0c4dd505"
FILES = ("test.jsonl", *(f"test{i}.jsonl" for i in range(2, 7)))
SPLITS = Path(__file__).parent / "splits"
SALT = "gampo-train / LiveCodeBench v6 Hard / split 1"
HASHES = Path(__file__).with_name("lcb_v6_files.json")


def cache():
    return Path(
        os.environ.get(
            "LCB_V6_DIR", Path.home() / ".cache/gampo-train/livecodebench" / REVISION
        )
    )


def question(row):
    prompt = row["question_content"].strip()
    if row["starter_code"]:
        prompt += (
            "\n\nComplete the following Python 3 class.\n\n"
            + row["starter_code"].strip()
        )
    else:
        prompt += (
            "\n\nRead standard input and print the required output using Python 3."
        )
    return prompt + "\nReturn a complete solution in a single Python code block."


def freeze(directory, destination):
    records = {}
    hashes = json.loads(HASHES.read_text())
    for name in FILES:
        running = hashlib.sha256()
        with (directory / name).open("rb") as stream:
            while True:
                offset = stream.tell()
                line = stream.readline()
                if not line:
                    break
                running.update(line)
                row = json.loads(line)
                if row["difficulty"] != "hard":
                    continue
                key = row["platform"] + "/" + row["question_id"]
                if key in records:
                    raise ValueError(f"duplicate task {key}")
                records[key] = dict(
                    task_id=key,
                    shard=name,
                    offset=offset,
                    size=len(line),
                    source_sha256=hashlib.sha256(line).hexdigest(),
                    prompt_sha256=hashlib.sha256(question(row).encode()).hexdigest(),
                )
        if running.hexdigest() != hashes[name]:
            raise ValueError(f"wrong source revision for {name}")
    if (
        len(records) != 350
        or len({x["prompt_sha256"] for x in records.values()}) != 350
    ):
        raise ValueError("expected 350 unique Hard tasks and prompts")
    ordered = sorted(
        records, key=lambda key: hashlib.sha256((SALT + "\0" + key).encode()).digest()
    )
    destination.mkdir(parents=True, exist_ok=True)
    for name, ids in (("train_200", ordered[:200]), ("holdout_150", ordered[200:])):
        data = dict(revision=REVISION, salt=SALT, tasks=[records[k] for k in ids])
        (destination / f"lcb_v6_hard_{name}.json").write_text(
            json.dumps(data, indent=2) + "\n"
        )


def source(ref, directory):
    if ref["shard"] not in FILES or ref["offset"] < 0 or ref["size"] <= 0:
        raise ValueError("invalid dataset reference")
    with (directory / ref["shard"]).open("rb") as f:
        f.seek(ref["offset"])
        line = f.read(ref["size"])
    if hashlib.sha256(line).hexdigest() != ref["source_sha256"]:
        raise ValueError("benchmark row digest mismatch")
    row = json.loads(line)
    if (
        ref["task_id"] != row["platform"] + "/" + row["question_id"]
        or hashlib.sha256(question(row).encode()).hexdigest() != ref["prompt_sha256"]
    ):
        raise ValueError("task identity or prompt changed")
    return row


def private_cases(value):
    if value.lstrip().startswith("["):
        return json.loads(value)
    data = zlib.decompress(base64.b64decode(value, validate=True))
    # The published wire format wraps a single JSON string. Read the literal
    # without evaluating pickle or importing/resolving any pickle-provided object.
    literal = None
    for op, arg, pos in pickletools.genops(data):
        if (
            op.name in ("BINUNICODE", "SHORT_BINUNICODE", "BINUNICODE8")
            and literal is None
        ):
            literal = arg
        elif op.name not in ("PROTO", "FRAME", "MEMOIZE", "STOP"):
            raise ValueError(f"unexpected dataset serialization opcode {op.name}")
        if op.name == "STOP" and pos != len(data) - 1:
            raise ValueError("trailing dataset bytes")
    return json.loads(literal)


def task(ref, directory):
    row = source(ref, directory)
    return dict(
        task_id=ref["task_id"],
        prompt=question(row),
        chat=True,
        verifier_type="lcb_python",
        source=ref,
    )


def judge(record, answer):
    from strata_kernels.python_verifier import run_cases
    import re

    # Use the last closed Python block, as the generation prompt requests.
    blocks = re.findall(
        r"(?ms)^```(?:python3?|py)?[ \t]*\r?\n(.*?)^```[ \t]*(?:\r?$)", answer
    )
    code = blocks[-1].strip() if blocks else answer.strip()
    if not code or len(code.encode()) > 65536:
        return False
    row = source(record["source"], cache())
    func = json.loads(row["metadata"]).get("func_name")
    if func:
        if not func.isidentifier():
            raise ValueError("invalid published function name")
        code = (
            "from typing import *\nfrom collections import *\nfrom functools import *\nfrom itertools import *\nfrom math import *\nfrom heapq import *\nfrom bisect import *\n"
            + code
        )
        code += (
            "\nimport json, sys\nprint(json.dumps(getattr(Solution(), "
            + repr(func)
            + ")(*[json.loads(line) for line in sys.stdin])))\n"
        )

    def check(cases):
        if not cases or any(
            c["testtype"] != ("functional" if func else "stdin") for c in cases
        ):
            raise ValueError("unsupported or empty official suite")
        return run_cases(
            code,
            [dict(stdin=c["input"], stdout=c["output"]) for c in cases],
            comparison="json" if func else "lcb",
        )

    return check(json.loads(row["public_test_cases"])) and check(
        private_cases(row["private_test_cases"])
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=cache())
    parser.add_argument("--splits", type=Path, default=SPLITS)
    opt = parser.parse_args()
    freeze(opt.dataset, opt.splits)
