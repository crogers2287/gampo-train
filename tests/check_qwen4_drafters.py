"""Compare the split verifier's greedy tokens with and without each real drafter."""

import argparse
import json
from pathlib import Path
import re
import sys
import tempfile


def check(args):
    sys.path.insert(0, str(args.basalt_source / "tools"))
    from greedy_identity import run

    prompts = ["9707", "40,1079,264,1296"]
    options = [
        "--model", str(args.pack), "--gpu", "0,1", "--gpu-mode", "split",
        "--expert-profile", str(args.basalt_source / "data/profiles/qwen4exp-40x256.prof"),
        "--max-context", "256", "--short-read", "256", "--prefill", "256",
        "--prompt-cache", "0",
    ]
    if args.overlay:
        options += ["--loop-overlay", str(args.overlay), "--loop-passes", str(args.passes)]
    reference = None
    evidence = {}
    with tempfile.TemporaryDirectory() as tmp:
        for name in ("verifier", "mtp", "dflash2"):
            draft = ["--spec", "0"] if name == "verifier" else ["--drafter", name, "--spec", "4"]
            tokens = run(name, str(args.engine), options + draft, prompts, 24, Path(tmp))
            log = (Path(tmp) / f"{name}.err").read_text()
            counts = [(int(a), int(b)) for a, b in re.findall(r"drafts accepted (\d+) of (\d+)", log)]
            if not tokens or len(tokens) != len(prompts) or not all(tokens) or len(counts) != len(prompts):
                raise RuntimeError(f"{name} failed to complete both prompts\n{log[-2400:]}")
            if name == "verifier":
                reference = tokens
            elif tokens != reference or not all(0 < a < b for a, b in counts):
                raise AssertionError(f"{name}: greedy tokens or acceptance check failed: {tokens}, {counts}")
            evidence[name] = dict(tokens=tokens, accepted_offered=counts)
    print(json.dumps(evidence, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for arg in ("engine", "basalt-source", "pack"):
        p.add_argument("--" + arg, required=True, type=Path)
    p.add_argument("--overlay", type=Path)
    p.add_argument("--passes", type=int, choices=(1, 2, 3), default=2)
    check(p.parse_args())
