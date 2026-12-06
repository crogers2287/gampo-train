"""Compare loop-enabled engines on a fixed pack, overlay, GPU placement and prompts."""

import argparse
import hashlib
import json
from pathlib import Path
import statistics
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from strata_kernels.qwen4_rollouts import rollout_engine


def generate(proc, prompt, count):
    before = time.perf_counter()
    proc.stdin.write(f"GEN {count} temperature=0 {','.join(map(str, prompt))}\n")
    proc.stdin.flush()
    ids = []
    first = None
    for line in proc.stdout:
        if line.startswith("T "):
            if first is None:
                first = time.perf_counter()
            ids.append(int(line.split()[1]))
        elif line.startswith("DONE"):
            if len(ids) < 2:
                raise RuntimeError("insufficient tokens for a decode interval")
            end = time.perf_counter()
            return dict(
                tokens=ids,
                ttft_s=first - before,
                total_s=end - before,
                decode_tps=(len(ids) - 1) / (end - first),
            )
        elif line.startswith("ERR "):
            raise RuntimeError(line.rstrip())
    raise RuntimeError("incomplete benchmark request")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--engine", action="append", required=True, metavar="LABEL=EXECUTABLE")
    for name in ("pack", "expert-profile", "overlay", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--profile", required=True)
    p.add_argument("--count", type=int, default=48)
    p.add_argument("--repeats", type=int, default=3)
    args = p.parse_args()
    if args.repeats < 1 or not 2 <= args.count <= 248:
        p.error("expected positive repetitions and 2–248 generated tokens")
    binaries = dict(s.split("=", 1) for s in args.engine)
    if len(binaries) != len(args.engine):
        p.error("each build needs a distinct label")
    prompts = [[9707], [40, 1079, 264, 1296]]

    def digest(path):
        with open(path, "rb") as f:
            return hashlib.file_digest(f, "sha256").hexdigest()

    result = dict(
        profile=args.profile,
        base_sha256=digest(args.pack),
        overlay_sha256=digest(args.overlay),
        binary_sha256={k: digest(v) for k, v in binaries.items()},
        prompts=prompts,
        count=args.count,
        repeats=args.repeats,
        sessions=[],
    )
    reference = {}
    for label in [*binaries, *reversed(binaries)]:
        started = time.perf_counter()
        with rollout_engine(
            binaries[label],
            args.pack,
            args.expert_profile,
            args.profile,
            args.overlay,
            256,
            args.output.with_suffix(".log"),
        ) as proc:
            session = dict(label=label, load_s=time.perf_counter() - started, rows=[])
            for ids in prompts:
                generate(proc, ids, args.count)
            for _ in range(args.repeats):
                for index, ids in enumerate(prompts):
                    row = generate(proc, ids, args.count)
                    row["prompt"] = index
                    row["tokens_match"] = row["tokens"] == reference.setdefault(index, row["tokens"])
                    session["rows"].append(row)
        result["sessions"].append(session)
        args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
        if not all(row["tokens_match"] for row in session["rows"]):
            raise RuntimeError(f"{label} changed a greedy continuation; see {args.output}")
        print(
            label,
            "median decode tok/s",
            statistics.median(r["decode_tps"] for r in session["rows"]),
            flush=True,
        )


if __name__ == "__main__":
    main()
