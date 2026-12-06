"""Capture complete teacher-forced target and top-16 log probabilities from native Basalt."""

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory


def score(command, tokens):
    if len(tokens) < 2 or any(not 0 <= i < 248320 for i in tokens):
        raise ValueError("expected two or more valid Qwen4 tokens")

    def wait_line(stream, marker):
        for line in stream:
            if line.startswith("ERR "):
                raise RuntimeError(line.rstrip())
            if line.startswith(marker):
                return
        raise RuntimeError(f"Basalt exited before {marker.strip()}")

    with TemporaryDirectory() as tmp:
        rows_file = Path(tmp) / "rows.txt"
        proc = subprocess.Popen(
            [*command, "--ppl-out", str(rows_file)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        try:
            wait_line(proc.stdout, "READY ")
            ids = ",".join(map(str, tokens))
            proc.stdin.write(f"GEN 1 score=0 score_top=16 ppl_t=1 {ids}\n")
            proc.stdin.flush()
            wait_line(proc.stdout, "DONE ")
            proc.stdin.write("QUIT\n")
            proc.stdin.flush()
            if proc.wait(timeout=60) != 0:
                raise RuntimeError("Basalt failed at shutdown")
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
            proc.stdout.close()
            proc.stdin.close()
        rows = []
        for line in rows_file.read_text().splitlines():
            p, label, logp, lse, *top = line.split()
            ids, lps = zip(*(pair.split(":") for pair in top))
            row = dict(
                position=int(p),
                target=int(label),
                logprob=float(logp),
                logsumexp=float(lse),
                top_ids=list(map(int, ids)),
                top_logprobs=list(map(float, lps)),
            )
            if len(ids) != 16 or row["position"] != len(rows) or row["target"] != tokens[len(rows) + 1]:
                raise ValueError("incomplete or misaligned native probability row")
            rows.append(row)
        if len(rows) != len(tokens) - 1:
            raise ValueError("Basalt did not score the entire token sequence")
        return dict(tokens=tokens, rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--engine", required=True)
    parser.add_argument("--pack", required=True)
    parser.add_argument("--gpu", default="0,1")
    parser.add_argument("--tokens", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("engine_flags", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    ids = [int(i) for i in args.tokens.split(",")]
    flags = args.engine_flags
    cmd = [
        args.engine,
        "--serve",
        "--model",
        args.pack,
        "--gpu",
        args.gpu,
        "--max-context",
        str(max(256, len(ids) + 8)),
        "--prompt-cache",
        "0",
        *(flags[1:] if flags[:1] == ["--"] else flags),
    ]
    record = score(cmd, ids)
    with open(args.pack, "rb") as f:
        record["base_sha256"] = hashlib.file_digest(f, "sha256").hexdigest()
    with open(args.engine, "rb") as f:
        record["engine_sha256"] = hashlib.file_digest(f, "sha256").hexdigest()
    args.output.write_text(json.dumps(record, indent=2) + "\n")
