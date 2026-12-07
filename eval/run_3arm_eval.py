"""Freeze the comparison, generate blinded answers and score complete paired trials."""

import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from eval.canaries import tasks as canaries
from eval.lcb_hard import cache, SPLITS, task as lcb_task
from eval.local_swe_harness import prepare
from strata_kernels.basalt_pin import file_sha256, verify_engine
from strata_kernels.basalt_loader import BasaltExperts
from strata_kernels.qwen4_rollouts import (
    completion,
    encode_prompt,
    pack_tokenizer,
    rollout_context,
    rollout_engine,
    sample,
    verify,
)
from strata_kernels.rsi_tasks import digest

BASE = "bf3508be2b110236fe6142182821ef774a7dce3fa18f0c5dc94cd7c49d2531fb"
SEEDS = [818, 819, 820, 821]
DECODE = dict(max_new_tokens=2048, temperature=0.2)
ROLES = {"stock": ("stock", 1), "matched": ("matched", 1), "looped": ("loop", 2)}


def atomic(file, data):
    with tempfile.NamedTemporaryFile(mode="w", dir=file.parent, delete=False) as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name, file)


def manifest(output):
    registry, patches = prepare(output.parent / "canary_repos")
    fixed = json.loads((SPLITS / "lcb_v6_hard_holdout_150.json").read_text())
    tasks = [["canary", t] for t in [*canaries(), *patches]]
    tasks.extend(["holdout", lcb_task(row, cache())] for row in fixed["tasks"])
    if len(tasks) != 174 or len({t["task_id"] for _, t in tasks}) != 174:
        raise ValueError("expected 150 locked tasks and 24 canaries")
    atomic(
        output,
        dict(
            base_sha256=BASE,
            seeds=SEEDS,
            decoding=DECODE,
            tasks=tasks,
            train_split_sha256=file_sha256(SPLITS / "lcb_v6_hard_train_200.json"),
            holdout_split_sha256=file_sha256(SPLITS / "lcb_v6_hard_holdout_150.json"),
        ),
    )
    print(registry)


def reference(file):
    obj = json.loads(file.read_text())
    pinned = json.loads((ROOT / "eval/protocol.json").read_text())
    if file_sha256(file) != pinned["manifest_sha256"]:
        raise ValueError("experiment manifest changed")
    if any(obj[k] != pinned[k] for k in ("train_split_sha256", "holdout_split_sha256")):
        raise ValueError("split differs from preregistered cohort")
    if (obj["base_sha256"], obj["seeds"], obj["decoding"]) != (BASE, SEEDS, DECODE):
        raise ValueError("experiment protocol changed")
    for suite, count in (("train_200", 200), ("holdout_150", 150)):
        key = "train" if count == 200 else "holdout"
        if obj[key + "_split_sha256"] != file_sha256(
            SPLITS / f"lcb_v6_hard_{suite}.json"
        ):
            raise ValueError("split digest mismatch")
    return obj


def check_device_pair(devices):
    if (len(devices) != 2 or devices[0] == devices[1]
            or not all(d.startswith("GPU-") for d in devices)):
        raise ValueError("use physical CUDA GPU UUIDs for memory accounting")


def measured_vram(csv, devices):
    check_device_pair(devices)
    peaks = {}
    capacities = {}
    with csv.open() as samples:
        for line in samples:
            fields = [v.strip() for v in line.split(",")]
            if len(fields) != 3 or not all(v.isdigit() for v in fields[1:]):
                continue
            device, used, capacity = fields[0], int(fields[1]), int(fields[2])
            if (device not in devices or used > capacity
                    or capacities.setdefault(device, capacity) != capacity):
                raise ValueError("inconsistent physical GPU memory samples")
            peaks[device] = max(peaks.get(device, 0), used)
    if set(peaks) != set(devices):
        raise RuntimeError("incomplete device VRAM measurements")
    return dict(
        devices=devices,
        peak_mib=[peaks[d] for d in devices],
        total_mib=[capacities[d] for d in devices],
    )


@contextmanager
def monitor(folder):
    devices = os.environ["CUDA_VISIBLE_DEVICES"].split(",")
    check_device_pair(devices)
    csv = folder / "memory.csv"
    with csv.open("a") as out:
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
            stdout=out,
        )
        try:
            yield
        finally:
            proc.terminate()
            proc.wait()
    atomic(folder / "peak.json", measured_vram(csv, devices))


def generate(a):
    m = reference(a.manifest)
    role, passes = ROLES[a.arm]
    if bool(a.overlay) != (a.arm != "stock"):
        raise ValueError("wrong overlay for arm")
    folder = a.out / a.arm
    folder.mkdir(exist_ok=True, parents=True)
    stamp = dict(
        role=a.arm,
        passes=passes,
        engine_sha256=verify_engine(a.engine, role=role),
        manifest_sha256=file_sha256(a.manifest),
        overlay_sha256=file_sha256(a.overlay) if a.overlay else None,
        hw=a.hw_profile,
    )
    provenance = folder / "generation.json"
    if provenance.exists() and json.loads(provenance.read_text()) != stamp:
        raise ValueError("resume fingerprint mismatch")
    atomic(provenance, stamp)
    with BasaltExperts.open(a.pack) as pack:
        if pack.sha256() != BASE:
            raise ValueError("wrong immutable base")
        tok = pack_tokenizer(pack, a.expert_profile.parents[2])
        inputs = [encode_prompt(tok, t) for _, t in m["tasks"]]
        room = rollout_context(max(map(len, inputs)), DECODE["max_new_tokens"])
        with (
            monitor(folder),
            rollout_engine(
                a.engine,
                a.pack,
                a.expert_profile,
                a.hw_profile,
                a.overlay,
                room,
                folder / "engine.log",
                passes=passes,
                single_pass_adapter=a.arm == "matched",
            ) as engine,
        ):
            for (suite, t), prompt in zip(m["tasks"], inputs):
                for seed in SEEDS:
                    key = digest([suite, t["task_id"], seed])
                    dest = folder / (key + ".json")
                    if dest.exists():
                        continue
                    ids, old = sample(
                        engine,
                        prompt,
                        DECODE["max_new_tokens"],
                        seed,
                        temperature=DECODE["temperature"],
                    )
                    _, _, answer = completion(
                        tok,
                        ids,
                        old,
                        eos=pack.metadata["tokenizer.ggml.eos_token_id"],
                        stop=t.get("stop"),
                    )
                    atomic(
                        dest,
                        dict(
                            suite=suite,
                            task_id=t["task_id"],
                            task_sha256=digest(t),
                            seed=seed,
                            tokens=len(ids),
                            answer=answer,
                        ),
                    )
    atomic(folder / "seal.json", seal(m, a.manifest, folder, a.arm))
    print("generation finished", a.arm, flush=True)


def journal_digest(m, folder):
    """Hash the expected trial files without parsing the model's answers."""
    keys = sorted(
        digest([suite, task["task_id"], seed])
        for suite, task in m["tasks"]
        for seed in SEEDS
    )
    checksum = hashlib.sha256()
    for key in keys:
        checksum.update(bytes.fromhex(key))
        checksum.update(bytes.fromhex(file_sha256(folder / (key + ".json"))))
    return checksum.hexdigest()


def seal(m, manifest_file, folder, role):
    stamp = json.loads((folder / "generation.json").read_text())
    peak = json.loads((folder / "peak.json").read_text())
    if (stamp["role"], stamp["passes"], stamp["manifest_sha256"]) != (
        role, ROLES[role][1], file_sha256(manifest_file)
    ):
        raise ValueError("journal provenance differs from the requested arm")
    vram = measured_vram(folder / "memory.csv", peak["devices"])
    if (vram["peak_mib"] != peak["peak_mib"]
            or vram["total_mib"] != peak.get("total_mib", vram["total_mib"])):
        raise ValueError("reported peak or capacity differs from physical measurements")
    return dict(
        **stamp,
        base_sha256=m["base_sha256"],
        trials=len(m["tasks"]) * len(SEEDS),
        journal_sha256=journal_digest(m, folder),
        vram=vram,
    )


def scored_arm(m, manifest_file, folder, role, passes, training_root=None, *, expected_devices=None):
    receipt = seal(m, manifest_file, folder, role)
    if receipt["passes"] != passes or receipt["hw"] != "dual_5060ti_16gb":
        raise ValueError("generation does not match locked protocol")
    vram = receipt["vram"]
    if (
        any(not 12 * 1024 < cap <= 16 * 1024 for cap in vram["total_mib"])
        or (expected_devices is not None and vram["devices"] != expected_devices)
    ):
        raise ValueError("evaluation GPU pair or reported peak differs from physical measurements")
    seal_file = folder / "seal.json"
    if seal_file.exists() and json.loads(seal_file.read_text()) != receipt:
        raise ValueError("generation differs from its blinded journal seal")
    arm = dict(
        base_sha256=BASE,
        engine_sha256=receipt["engine_sha256"],
        journal_sha256=receipt["journal_sha256"],
        overlay_sha256=receipt["overlay_sha256"],
        passes=passes,
        decoding=DECODE,
        results=[],
        vram=vram,
    )
    if training_root is not None:
        training = json.loads((training_root / (role + ".json")).read_text())
        if (
            training["overlay_sha256"] != arm["overlay_sha256"]
            or training["recipe"]["train_split_sha256"] != m["train_split_sha256"]
        ):
            raise ValueError("unmatched training receipt")
        protocol_path = ROOT / "eval/protocol.json"
        recipe = training["recipe"]
        expected = json.loads(protocol_path.read_text())
        if (
            recipe["sft_tokens"],
            recipe["trainable_params"],
            recipe["protocol_sha256"],
        ) != (expected["sft_targets_per_arm"], 65556, file_sha256(protocol_path)):
            raise ValueError(
                "training receipt differs from the preregistered budget or recipe"
            )
        arm["training"] = recipe
    for suite, task in m["tasks"]:
        for seed in SEEDS:
            row = json.loads(
                (
                    folder / (digest([suite, task["task_id"], seed]) + ".json")
                ).read_text()
            )
            if (row["suite"], row["task_id"], row["task_sha256"], row["seed"]) != (
                suite,
                task["task_id"],
                digest(task),
                seed,
            ):
                raise ValueError("incorrect generation provenance")
            row["passed"] = verify(task, row.pop("answer"))
            arm["results"].append(row)
    return arm


def score(a):
    m = reference(a.manifest)
    os.environ["GAMPO_REPO_REGISTRY"] = str(a.registry.resolve(strict=True))
    comparison = dict(
        mode="three_arm",
        base_sha256=BASE,
        seeds=SEEDS,
        decoding=DECODE,
        arms={},
        tasks=[
            dict(suite=s, task_id=t["task_id"], task_sha256=digest(t))
            for s, t in m["tasks"]
        ],
    )
    devices = None
    for role, (_, passes) in ROLES.items():
        comparison["arms"][role] = scored_arm(
            m,
            a.manifest,
            a.out / role,
            role,
            passes,
            a.training if role != "stock" else None,
            expected_devices=devices,
        )
        devices = comparison["arms"][role]["vram"]["devices"]
    file = a.out / "comparison.json"
    atomic(file, comparison)
    cmd = [ROOT / "sidecars/ledger/target/release/ledger", "coding", file]
    verdict = json.loads(subprocess.check_output(cmd))
    verdict["peak_mib"] = {
        r: arm["vram"]["peak_mib"] for r, arm in comparison["arms"].items()
    }
    if a.previous:
        prior = scored_arm(m, a.manifest, a.previous / "looped", "looped", 2, expected_devices=devices)
        if (
            prior["overlay_sha256"]
            != "9365b61e27aae803fe39adea113be38c13775a79a780b41a772b45b0becd8469"
        ):
            raise ValueError("incorrect previous two-pass checkpoint")
        auxiliary = dict(
            comparison,
            mode="nightly",
            arms=dict(
                stock=comparison["arms"]["stock"],
                current=prior,
                candidate=comparison["arms"]["looped"],
            ),
        )
        extra_file = a.out / "previous-comparison.json"
        atomic(extra_file, auxiliary)
        prior_verdict = json.loads(
            subprocess.check_output([cmd[0], "coding", extra_file])
        )
        atomic(a.out / "previous-verdict.json", prior_verdict)
        verdict["delta_vs_previous_t2"] = prior_verdict["delta_vs_control"]
    atomic(a.out / "verdict.json", verdict)
    print(json.dumps(verdict, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    plan = sub.add_parser("freeze")
    plan.add_argument("--manifest", type=Path, required=True)
    gen = sub.add_parser("generate")
    for key in ("manifest", "pack", "engine", "expert-profile", "out"):
        gen.add_argument("--" + key, type=Path, required=True)
    gen.add_argument("--overlay", type=Path)
    gen.add_argument("--arm", choices=ROLES, required=True)
    gen.add_argument("--hw-profile", required=True)
    sealed = sub.add_parser("seal", help="fingerprint a complete journal without grading answers")
    sealed.add_argument("--arm", choices=ROLES, required=True)
    sealed.add_argument("--manifest", type=Path, required=True)
    sealed.add_argument("--out", type=Path, required=True)
    judge = sub.add_parser("score")
    for key in ("manifest", "out", "training", "registry"):
        judge.add_argument("--" + key, type=Path, required=True)
    judge.add_argument(
        "--previous",
        type=Path,
        help="supplementary generations from the prior qualified T=2 overlay",
    )
    args = p.parse_args()
    if args.command == "freeze":
        manifest(args.manifest)
    elif args.command == "generate":
        generate(args)
    elif args.command == "seal":
        receipt = seal(reference(args.manifest), args.manifest, args.out / args.arm, args.arm)
        print(json.dumps(receipt, indent=2))
    else:
        score(args)
