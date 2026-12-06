"""Profile genuine coding continuations through the native rollout and checkpointed GRPO backward."""

import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from strata_kernels.basalt_loader import BasaltExperts
from strata_kernels.qwen4_model import Qwen4Model
from strata_kernels.qwen4_overlay import LoopOverlay
from strata_kernels.qwen4_rollouts import (
    completion,
    pack_tokenizer,
    rollout_context,
    rollout_engine,
    sample,
    verify,
)
from strata_kernels.qwen4_training import Optimizer, advantages, objective

PROMPT = '''"""Read an initial array and a list of queries from standard input. The first line is n q, the second n integers, and the remaining q lines are queries. Reverse, add and assign affect an inclusive 1-based interval. Sum, min and max print the respective interval statistic. Insert i v inserts before index i (n+1 appends), delete l r erases an interval, and move l r i reinserts it before index i in the remaining array. Empty ranges are never queried. Support 200000 operations in expected logarithmic time each. Implement a complete implicit treap with lazy propagation. Include functions for all operations, input handling and a main entry point. Output only the complete Python program."""
'''
CASES = [
    {
        "stdin": "4 8\n3 1 4 2\nsum 1 4\nreverse 1 3\nadd 2 4 2\nmin 2 4\nassign 1 2 7\nmax 1 4\nmove 1 2 3\nsum 1 2\n",
        "stdout": "10\n3\n7\n9\n",
    },
    {
        "stdin": "1 5\n-5\ninsert 1 8\nsum 1 2\ndelete 2 2\ninsert 2 -4\nmin 1 2\n",
        "stdout": "3\n-4\n",
    },
]


@contextmanager
def measure(stage, folder, devices, report):
    csv = folder / (stage + ".csv")
    started = time.monotonic()
    with csv.open("w") as output:
        proc = subprocess.Popen(
            [
                "nvidia-smi",
                "-i",
                ",".join(devices),
                "--query-gpu=uuid,memory.used,memory.total",
                "--format=csv,noheader,nounits",
                "-lms",
                "200",
            ],
            stdout=output,
        )
        try:
            yield
        finally:
            proc.terminate()
            proc.wait()
            peaks = {}
            for line in csv.read_text().splitlines():
                fields = line.split(",")
                if len(fields) != 3:
                    continue
                gpu, used, total = [s.strip() for s in fields]
                peaks[gpu] = [max(peaks.get(gpu, [0])[0], int(used)), int(total)]
            if set(peaks) != set(devices):
                raise RuntimeError(f"incomplete nvidia-smi sampling: {peaks}")
            report.update(
                elapsed_s=time.monotonic() - started,
                device_peak_mib=[peaks[i][0] for i in devices],
                device_total_mib=[peaks[i][1] for i in devices],
            )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("pack", "overlay", "output", "engine", "expert-profile"):
        p.add_argument("--" + arg, type=Path, required=True)
    p.add_argument("--profile", required=True)
    p.add_argument("--lengths", type=int, nargs="+", default=[512, 1024, 2048])
    opts = p.parse_args()
    devices = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
    if len(devices) != 2 or not all(d.startswith("GPU-") for d in devices):
        p.error("use two physical GPU UUIDs in CUDA_VISIBLE_DEVICES")
    opts.output.mkdir(parents=True, exist_ok=False)
    os.environ.update(
        GAMPO_BASALT_ENGINE=str(opts.engine),
        GAMPO_EXPERT_PROFILE=str(opts.expert_profile),
    )
    os.environ["PYTHONUNBUFFERED"] = "1"
    largest = max(opts.lengths)
    records = {}

    def save():
        (opts.output / "profile.json").write_text(
            json.dumps(records, indent=2, allow_nan=False) + "\n"
        )

    with BasaltExperts.open(opts.pack) as pack:
        base = pack.sha256()
        with opts.engine.open("rb") as f:
            binary = hashlib.file_digest(f, "sha256").hexdigest()
        records.update(
            profile=opts.profile, base_sha256=base, engine_sha256=binary, stages={}
        )
        tokenizer = pack_tokenizer(pack, opts.expert_profile.parents[2])
        prompt = tokenizer.encode(PROMPT)
        sequences = []
        rollout = records["stages"]["rollout"] = {}
        # The real trainer holds the frozen head and optimizer while the rollout child runs.
        overlay = LoopOverlay.load(opts.overlay, base_sha256=base, device="cuda:0")
        model = Qwen4Model(pack, overlay=overlay, profile=opts.profile)
        optimizer = Optimizer(overlay, 2e-5)
        try:
            with measure("rollout", opts.output, devices, rollout):
                with rollout_engine(
                    opts.engine,
                    opts.pack,
                    opts.expert_profile,
                    opts.profile,
                    opts.overlay,
                    rollout_context(len(prompt), largest),
                    opts.output / "basalt.log",
                ) as proc:
                    for seed in range(818, 822):
                        ids, lp = sample(proc, prompt, largest, seed)
                        ids, lp, answer = completion(
                            tokenizer,
                            ids,
                            lp,
                            eos=pack.metadata["tokenizer.ggml.eos_token_id"],
                            stop=None,
                        )
                        verdict = verify(
                            dict(verifier_type="python_stdio", cases=CASES), answer
                        )
                        sequences.append(
                            dict(seed=seed, ids=ids, lp=lp, passed=verdict)
                        )
            (opts.output / "rollouts.json").write_text(
                json.dumps(sequences, allow_nan=False)
            )
            rollout.update(
                prompt_tokens=len(prompt),
                generated_tokens=[len(s["ids"]) for s in sequences],
                passed=[s["passed"] for s in sequences],
            )
            selected = max(
                range(len(sequences)), key=lambda i: len(sequences[i]["ids"])
            )
            seq = sequences[selected]
            rewards = [
                (1 - 0.01 * len(s["ids"]) / largest) if s["passed"] else 0.0
                for s in sequences
            ]
            advantage = advantages(rewards)[selected]
            for length in opts.lengths:
                take = length + 1 - len(prompt)
                if not 0 < take <= len(seq["ids"]):
                    raise ValueError(
                        f"sampled continuation cannot cover {length} input tokens"
                    )
                # Each length starts from the exact same behavior checkpoint.
                overlay.load_state_dict(
                    LoopOverlay.load(opts.overlay, base_sha256=base).state_dict()
                )
                optimizer = Optimizer(overlay, 2e-5)
                ids = prompt + seq["ids"][:take]
                labels = [-100] * (len(prompt) - 1) + seq["ids"][:take]
                key = f"backward_{length}"
                row = records["stages"][key] = dict(
                    input_tokens=length,
                    response_targets=take,
                    seed=seq["seed"],
                    group_advantage=advantage,
                )
                save()
                with measure(key, opts.output, devices, row):
                    loss, metrics = objective(
                        model,
                        ids[:-1],
                        labels,
                        0.03,
                        old=seq["lp"][:take],
                        advantage=advantage,
                    )
                    loss.backward()
                    row.update(metrics=metrics, grad_norm=optimizer.step())
                    for index in range(2):
                        torch.cuda.synchronize(index)
                save()
                print(key, row, flush=True)
        except Exception as exc:
            records["error"] = str(exc)
            raise
        finally:
            save()


if __name__ == "__main__":
    main()
