"""Train paired one- and two-pass policies with equal supervised and RLVR action counts."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import fcntl
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from eval.lcb_hard import cache, SPLITS, task as lcb_task
from eval.run_3arm_eval import BASE, atomic, monitor
from strata_kernels.basalt_loader import BasaltExperts
from strata_kernels.basalt_pin import file_sha256, verify_engine
from strata_kernels.qwen4_model import Qwen4Model
from strata_kernels.warm_resume import WarmResume
from strata_kernels.qwen4_overlay import LoopOverlay
from strata_kernels.qwen4_rollouts import (
    completion,
    encode_prompt,
    pack_tokenizer,
    rollout_context,
    rollout_engine,
    sample,
    verify,
)
from strata_kernels.qwen4_training import Optimizer, advantages, objective, sft_examples

ROLES = ("matched", "looped")


def match_actions(groups):
    if len(groups["matched"]) != len(groups["looped"]):
        raise ValueError("unpaired trajectories")
    sizes = [
        min(len(x[0]), len(y[0])) for x, y in zip(groups["matched"], groups["looped"])
    ]
    if min(sizes) < 1:
        raise ValueError("empty policy trajectory")
    return {
        role: [(tokens[:n], old[:n]) for (tokens, old), n in zip(group, sizes)]
        for role, group in groups.items()
    }


def run(args):
    cfg = yaml.safe_load(args.config.read_text())
    protocol = json.loads((ROOT / "eval/protocol.json").read_text())
    split = SPLITS / "lcb_v6_hard_train_200.json"
    if file_sha256(split) != protocol["train_split_sha256"]:
        raise ValueError("train cohort changed")
    refs = json.loads(split.read_text())["tasks"]
    engines = {"matched": args.matched_engine, "looped": args.loop_engine}
    weights = {"matched": args.matched_warm, "looped": args.looped_warm}
    for role, path in engines.items():
        verify_engine(path, role="matched" if role == "matched" else "loop")
    if file_sha256(args.sft) != protocol["sft_corpus_sha256"]:
        raise ValueError("SFT corpus changed")
    for role in ROLES:
        records = list(
            map(
                json.loads,
                (args.warm_journals / role / "training.jsonl").read_text().splitlines(),
            )
        )
        if (
            records[-1]["event"] != "checkpoint"
            or records[-1]["base_sha256"] != BASE
            or records[-2]["tokens"] != protocol["sft_targets_per_arm"]
        ):
            raise ValueError("incomplete warm-up for " + role)
        if file_sha256(records[-1]["checkpoint"]) != file_sha256(weights[role]):
            raise ValueError("wrong warm checkpoint")
    hw = yaml.safe_load(args.config.with_name("hardware_profiles.yaml").read_text())[
        "profiles"
    ][args.hw_profile]["training"]
    context = hw["seq_len"]
    group = protocol["rlvr_group"]
    mix = protocol["rlvr_replay"]
    beta = protocol["rlvr_anchor_kl"]
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    with (
        (out / ".training.lock").open("a") as guard,
        monitor(out),
        BasaltExperts.open(args.pack) as pack,
    ):
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if pack.sha256() != BASE:
            raise ValueError("incorrect immutable base")
        models = {
            r: LoopOverlay.load(weights[r], base_sha256=BASE, device="cuda:0")
            for r in ROLES
        }
        model = Qwen4Model(
            pack,
            profile=args.hw_profile,
            overlay=models["looped"],
            native_engine=args.loop_engine,
            expert_profile=args.expert_profile,
        )
        tokenizer = pack_tokenizer(pack, args.expert_profile.parents[2])
        opts = {r: Optimizer(models[r], protocol["rlvr_lr"]) for r in ROLES}
        replay = iter(sft_examples(args.sft, tokenizer, context))
        totals = Counter()
        replay_tokens = 0
        positive = Counter()
        checkpoints = {
            r: WarmResume(
                out / (r + "-state"),
                SimpleNamespace(overlay=models[r]),
                opts[r],
                dict(
                    protocol=file_sha256(ROOT / "eval/protocol.json"),
                    warm=file_sha256(weights[r]),
                    engine=file_sha256(engines[r]),
                    hw=args.hw_profile,
                    role=r,
                ),
            )
            for r in ROLES
        }
        transaction = out / "paired-current.json"
        completed = 0
        if transaction.exists():
            last = json.loads(transaction.read_text())
            completed = last["completed"]
            for r in ROLES:
                n, tokens, _ = checkpoints[r].restore(last["states"][r])
                if n != completed:
                    raise ValueError("inconsistent paired training checkpoint")
                totals[r] = tokens
            positive.update(last["successful"])
            replay_tokens = last["replay_tokens"]
            for _ in range(completed):
                next(replay)
        for idx, ref in enumerate(refs[completed:], start=completed):
            task = lcb_task(ref, cache())
            prompt = encode_prompt(tokenizer, task)
            cap = min(protocol["rlvr_max_new_tokens"], context - len(prompt))
            if cap <= 0:
                raise ValueError("training prompt exceeds hardware context")
            samples = {}
            step = Path(tempfile.mkdtemp(prefix=f"step-{idx + 1:03}-", dir=out))
            for r in ROLES:
                snap = step / (r + "_behavior.safetensors")
                models[r].save(snap)
                torch.cuda.empty_cache()
                with rollout_engine(
                    engines[r],
                    args.pack,
                    args.expert_profile,
                    args.hw_profile,
                    snap,
                    rollout_context(len(prompt), cap),
                    step / (r + ".log"),
                    passes=1 if r == "matched" else 2,
                    single_pass_adapter=r == "matched",
                ) as engine:
                    samples[r] = [
                        sample(engine, prompt, cap, 818 + idx * group + i)
                        for i in range(group)
                    ]
            chosen = match_actions(samples)
            supervised = next(replay)
            replay_tokens += sum(i >= 0 for i in supervised[1])
            for role in ROLES:
                model.overlay = models[role]
                matched = role == "matched"
                rows = []
                for i, (ids, old) in enumerate(chosen[role]):
                    _, _, answer = completion(
                        tokenizer,
                        ids,
                        old,
                        eos=pack.metadata["tokenizer.ggml.eos_token_id"],
                        stop=None,
                    )
                    passed = verify(task, answer)
                    rows.append(
                        dict(
                            seed=818 + idx * group + i,
                            emitted=len(samples[role][i][0]),
                            tokens=ids,
                            old_logprobs=old,
                            passed=passed,
                            reward=(1 - 0.01 * len(ids) / cap) if passed else 0.0,
                            answer=answer,
                        )
                    )
                adv = advantages([r["reward"] for r in rows])
                for row, a in zip(rows, adv):
                    ids = row["tokens"]
                    labels = [-100] * (len(prompt) - 1) + ids
                    loss, metric = objective(
                        model,
                        (prompt + ids)[:-1],
                        labels,
                        beta,
                        old=row["old_logprobs"],
                        advantage=a,
                        single_pass_adapter=matched,
                    )
                    if metric["max_behavior_logprob_error"] > 0.0001:
                        raise FloatingPointError(
                            f"{role} behavior/trainer mismatch {metric}"
                        )
                    (loss * ((1 - mix) / group)).backward()
                    row.update(metrics=metric, advantage=a)
                    totals[role] += len(ids)
                    positive[role] += int(row["passed"])
                loss, replay_metric = objective(
                    model, *supervised, beta, single_pass_adapter=matched
                )
                (loss * mix).backward()
                norm = opts[role].step()
                checkpoint = step / (role + "_updated.safetensors")
                models[role].save(checkpoint)
                atomic(
                    step / (role + ".json"),
                    dict(
                        task_id=ref["task_id"],
                        trajectories=rows,
                        gradient_norm=norm,
                        replay=replay_metric,
                    ),
                )
            if totals["matched"] != totals["looped"]:
                raise RuntimeError("label budget drift")
            states = {
                r: checkpoints[r].save(idx + 1, totals[r], idx + 1) for r in ROLES
            }
            atomic(
                transaction,
                dict(
                    completed=idx + 1,
                    states=states,
                    replay_tokens=replay_tokens,
                    successful=dict(positive),
                    journal=step.name,
                ),
            )
            print(idx + 1, ref["task_id"], dict(totals), dict(positive), flush=True)
        for role in ROLES:
            dest = out / (role + ".safetensors")
            models[role].save(dest)
            reload = LoopOverlay.load(dest, base_sha256=BASE)
            if any(
                not torch.equal(v.cpu(), reload.state_dict()[k])
                for k, v in models[role].state_dict().items()
            ):
                raise RuntimeError("final checkpoint reload mismatch")
            params = sum(p[0].numel() for p in models[role].parameters())
            recipe = dict(
                trainable_params=params,
                sft_tokens=protocol["sft_targets_per_arm"],
                policy_tokens=totals[role],
                replay_tokens=replay_tokens,
                train_split_sha256=protocol["train_split_sha256"],
                protocol_sha256=file_sha256(ROOT / "eval/protocol.json"),
            )
            atomic(
                out / (role + ".json"),
                dict(
                    recipe=recipe,
                    overlay_sha256=file_sha256(dest),
                    successful_training_trials=positive[role],
                ),
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in (
        "config",
        "sft",
        "matched-warm",
        "looped-warm",
        "warm-journals",
        "matched-engine",
        "loop-engine",
        "expert-profile",
        "pack",
        "output",
    ):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--hw-profile", required=True)
    run(p.parse_args())
