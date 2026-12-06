"""SFT warm-up and verifier-rewarded GRPO on a standalone Qwen4 loop overlay."""

import argparse
from itertools import islice, groupby
import json
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import yaml

from .basalt_head import native_anchor
from .basalt_loader import BasaltExperts
from .basalt_pin import verify_engine
from .qwen4_model import Qwen4Model
from .qwen4_overlay import LoopOverlay
from .qwen4_rollouts import completion, encode_prompt, pack_tokenizer, rollout_context, rollout_engine, sample, verify


def sft_examples(path, tokenizer, context):
    """Plain UTF-8 paragraphs or JSONL text/prompt-response documents with causal labels."""
    with open(path, encoding="utf-8") as f:
        if Path(path).suffix == ".jsonl":
            records = (json.loads(line) for line in f if line.strip())
        else:
            records = (
                {"text": "".join(lines).rstrip("\n")}
                for blank, lines in groupby(f, lambda line: not line.strip())
                if not blank
            )
        for row in records:
            if "text" in row:
                prompt = []
                response = tokenizer.encode(row["text"])
            else:
                prompt = encode_prompt(tokenizer, row)
                response = tokenizer.encode(row["response"])
            ids = prompt + response
            labels = [-100] * max(0, len(prompt) - 1) + ids[max(len(prompt), 1) :]
            for i in range(0, len(ids) - 1, context):
                targets = labels[i : i + context]
                if any(t != -100 for t in targets):
                    yield ids[i : i + len(targets)], targets


def advantages(rewards):
    r = torch.tensor(rewards, dtype=torch.float64)
    if r.numel() < 2 or not r.isfinite().all():
        raise ValueError("GRPO needs a group of at least two finite rewards")
    return ((r - r.mean()) / (r.std(unbiased=False) + 1e-8)).tolist()


def policy_loss(logp, old, advantage, clip=0.2):
    if logp.shape != old.shape or not logp.numel() or not 0 < clip < 1:
        raise ValueError("invalid policy trajectory or clipping factor")
    ratio = (logp - old.detach()).exp()
    surrogate = torch.minimum(ratio * advantage, ratio.clamp(1 - clip, 1 + clip) * advantage)
    return -surrogate.mean()


class Optimizer:
    """FP32 Adam state on GPU 0, including when the stored overlay uses BF16."""

    def __init__(self, overlay, lr):
        self.params = list(overlay.parameters())
        self.master = [
            p if p.dtype == torch.float32 else torch.nn.Parameter(p.detach().float()) for p in self.params
        ]
        self.adam = torch.optim.Adam(self.master, lr=lr)

    def step(self):
        for weight, master in zip(self.params, self.master):
            if weight.grad is None:
                raise RuntimeError("missing overlay gradient")
            if weight is not master:
                master.grad = weight.grad.float()
        norm = torch.nn.utils.clip_grad_norm_(self.master, 1.0, error_if_nonfinite=True).item()
        self.adam.step()
        with torch.no_grad():
            for weight, master in zip(self.params, self.master):
                if weight is not master:
                    weight.copy_(master)
                weight.grad = None
        self.adam.zero_grad(set_to_none=True)
        return norm


def objective(model, ids, labels, beta, *, old=None, advantage=None, single_pass_adapter=False):
    labels = torch.tensor(labels, device=model.head_device)
    positions = (labels >= 0).nonzero().flatten()
    if not len(positions):
        raise ValueError("empty supervised trajectory")
    with torch.no_grad():
        stock = model.hidden(ids, [len(ids)], passes=1)
        anchor = native_anchor(model.pack, stock, positions)
    scores, _, kl = model(ids, [len(ids)], labels, passes=1 if single_pass_adapter else 2,
                          token_logprobs=True, anchor=anchor, single_pass_adapter=single_pass_adapter)
    selected = scores[positions]
    anchor_mean = kl / len(selected)
    drift = None
    if old is None:
        primary = -selected.mean()
    else:
        old = selected.new_tensor(old)
        primary = policy_loss(selected, old, advantage)
        drift = (selected.detach() - old).abs().max().item()
    return primary + beta * anchor_mean, dict(
        primary=primary.item(),
        anchor_kl=anchor_mean.item(),
        tokens=len(positions),
        max_behavior_logprob_error=drift,
    )


def train_sft(model, tokenizer, optimizer, args, config, context, accum, log):
    recipe = config["stage1_sft_warmup"]
    budget = args.budget if args.budget is not None else int(recipe["token_budget"])
    records = sft_examples(args.sft_data, tokenizer, context)
    steps = seen = examples = 0
    resume = None
    if getattr(args, "warm_state_dir", None):
        from .warm_resume import WarmResume
        from .basalt_pin import file_sha256
        key = dict(corpus=file_sha256(args.sft_data), base=model.overlay.base_sha256, budget=budget,
                   initial=file_sha256(args.init_overlay) if args.init_overlay else None,
                   seed=args.seed, profile=args.hw_profile, context=context, accum=accum, stage=recipe,
                   rank=model.overlay.rank, dtype=str(model.overlay.down.dtype), matched=args.single_pass_adapter)
        resume = WarmResume(args.warm_state_dir, model, optimizer, key)
        steps, seen, examples = resume.restore()
        if examples:
            for _ in islice(records, examples):
                pass
            log(dict(event="resume_sft", step=steps, tokens=seen, examples=examples))
    while seen < budget and (args.max_steps is None or steps < args.max_steps):
        batch = []
        used = 0
        for ids, labels in islice(records, accum):
            available = budget - seen - used
            valid = [i for i, t in enumerate(labels) if t >= 0]
            if len(valid) > available:
                cut = valid[available - 1] + 1
                ids, labels = ids[:cut], labels[:cut]
            count = min(available, len(valid))
            batch.append((ids, labels, count))
            used += count
            if used == budget - seen:
                break
        if not batch:
            break
        rows = []
        for ids, labels, count in batch:
            loss, row = objective(model, ids, labels, recipe["anchor_kl_beta"], single_pass_adapter=args.single_pass_adapter)
            (loss * (count / used)).backward()
            rows.append(row)
        norm = optimizer.step()
        steps += 1
        seen += used
        examples += len(batch)
        if resume and (steps % 10 == 0 or steps == 1 or seen == budget):
            resume.save(steps, seen, examples)
        log(dict(event="sft", step=steps, tokens=seen, gradient_norm=norm, rows=rows))
    if not steps:
        raise ValueError("SFT data contains no next-token targets")
    if resume and seen < budget and args.max_steps is None:
        raise ValueError("SFT corpus ended below the registered budget")
    return steps


def train_rlvr(model, tokenizer, optimizer, args, config, context, log):
    recipe = config["stage2_nightly_rlvr"]
    group = int(recipe["grpo_group_size"])
    cap = args.max_new_tokens or int(recipe["max_new_tokens"])
    limit = int(recipe["max_tasks_per_night"])
    if args.max_steps is not None:
        limit = min(limit, args.max_steps)
    beta = recipe["anchor_kl_beta"]
    length_weight = float(recipe.get("length_penalty_weight", 0))
    mix = float(recipe.get("replay_sft_ratio", 0))
    if group < 2 or not 0 <= mix < 1 or not 0 <= length_weight <= 1:
        raise ValueError("invalid RLVR recipe")
    if mix and not args.sft_data:
        raise ValueError("the configured replay mixture requires SFT data")
    replay = sft_examples(args.sft_data, tokenizer, context) if mix else None
    steps = 0
    with open(args.rlvr_data, encoding="utf-8") as f, TemporaryDirectory(dir=args.run_dir) as tmp:
        for line in islice((s for s in f if s.strip()), limit):
            task = json.loads(line)
            prompt = encode_prompt(tokenizer, task)
            count = min(cap, context - len(prompt))
            if not prompt or count < 1:
                raise ValueError("RLVR prompt leaves no room for a completion")
            snapshot = Path(tmp) / "overlay_behavior.safetensors"
            model.overlay.save(snapshot)
            torch.cuda.empty_cache()
            records = []
            with rollout_engine(
                args.loop_engine,
                args.pack,
                model.expert_profile,
                args.hw_profile,
                snapshot,
                rollout_context(len(prompt), count),
                args.run_dir / "rollouts.log",
                passes=1 if args.single_pass_adapter else 2, single_pass_adapter=args.single_pass_adapter,
            ) as engine:
                for i in range(group):
                    seed = args.seed + group * steps + i
                    tokens, old = sample(engine, prompt, count, seed)
                    tokens, old, text = completion(
                        tokenizer,
                        tokens,
                        old,
                        eos=model.pack.metadata["tokenizer.ggml.eos_token_id"],
                        stop=task.get("stop"),
                    )
                    passed = verify(task, text)
                    reward = (1 - length_weight * len(tokens) / count) if passed else 0.0
                    records.append(
                        dict(
                            seed=seed,
                            tokens=tokens,
                            old_logprobs=old,
                            text=text,
                            passed=passed,
                            reward=reward,
                        )
                    )
            adv = advantages([r["reward"] for r in records])
            for item, a in zip(records, adv):
                ids = prompt + item["tokens"]
                labels = [-100] * (len(prompt) - 1) + item["tokens"]
                loss, row = objective(model, ids[:-1], labels, beta, old=item["old_logprobs"], advantage=a, single_pass_adapter=args.single_pass_adapter)
                (loss * ((1 - mix) / group)).backward()
                item.update(advantage=a, metrics=row)
            policy_anchor_norm = (
                torch.stack([p.grad.detach().float().norm().square() for p in model.overlay.parameters()])
                .sum()
                .sqrt()
                .item()
            )
            replay_row = None
            if replay is not None:
                example = next(replay, None)
                if example is None:
                    replay = sft_examples(args.sft_data, tokenizer, context)
                    example = next(replay, None)
                if example is None:
                    raise ValueError("replay corpus contains no next-token targets")
                loss, replay_row = objective(model, *example, beta, single_pass_adapter=args.single_pass_adapter)
                (mix * loss).backward()
            norm = optimizer.step()
            steps += 1
            log(
                dict(
                    event="rlvr",
                    step=steps,
                    task_id=task["task_id"],
                    prompt_tokens=prompt,
                    trajectories=records,
                    replay=replay_row,
                    policy_anchor_gradient_norm=policy_anchor_norm,
                    gradient_norm=norm,
                )
            )
    if not steps:
        raise ValueError("no verifiable tasks in RLVR input")
    return steps


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--single-pass-adapter", action="store_true")
    parser.add_argument("--warm-state-dir", type=Path, help="periodic exact SFT checkpoints and resume pointer")
    parser.add_argument("--mode", choices=("sft", "rlvr"), required=True)
    for name in ("config", "run-dir", "out-overlay"):
        parser.add_argument("--" + name, type=Path, required=True)
    for name in ("pack", "init-overlay", "rlvr-data", "sft-data", "basalt-source", "loop-engine"):
        parser.add_argument("--" + name, type=Path)
    parser.add_argument("--hw-profile", required=True)
    parser.add_argument("--seed", type=int, default=818)
    for name in ("budget", "max-steps", "max-new-tokens", "accum"):
        parser.add_argument("--" + name, type=int)
    args = parser.parse_args(argv)
    numeric = (args.budget, args.max_steps, args.max_new_tokens, args.accum)
    if any(v is not None and v < 1 for v in numeric):
        parser.error("expected positive training limits")
    if args.mode == "sft" and not args.sft_data or args.mode == "rlvr" and not args.rlvr_data:
        parser.error("missing data for training mode")
    config = yaml.safe_load(args.config.read_text())
    hardware_file = args.config.with_name("hardware_profiles.yaml")
    if not hardware_file.exists():
        hardware_file = (
            Path(__file__).resolve().parents[1] / "basalt_strata_rsi_handoff/configs/hardware_profiles.yaml"
        )
    profile = yaml.safe_load(hardware_file.read_text())["profiles"][args.hw_profile]["training"]
    args.pack = args.pack or Path(config["paths"]["base_basalt"])
    args.loop_engine = args.loop_engine or os.environ.get("GAMPO_LOOP_ENGINE")
    if args.mode == "rlvr" and not args.loop_engine:
        parser.error("set --loop-engine or GAMPO_LOOP_ENGINE to the native loop-capable Basalt")
    if args.out_overlay.suffix != ".safetensors" or args.out_overlay.resolve() == args.pack.resolve():
        parser.error("expected a standalone safetensors checkpoint destination")
    args.run_dir.mkdir(parents=True, exist_ok=True)
    args.out_overlay.parent.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    with BasaltExperts.open(args.pack) as pack, (args.run_dir / "training.jsonl").open("a") as journal:

        def log(record):
            line = json.dumps(record, allow_nan=False)
            journal.write(line + "\n")
            journal.flush()
            print(line, flush=True)

        arch = config["loop_architecture"]
        if (arch["loop_layers"], arch["default_train_passes"]) != ([12, 27], 2):
            raise ValueError("expected the validated two-pass middle slice")
        dtype = {"float32": torch.float32, "bfloat16": torch.bfloat16}[arch["overlay_dtype"]]
        digest = pack.sha256()
        overlay = (
            LoopOverlay.load(args.init_overlay, base_sha256=digest, device="cuda:0")
            if args.init_overlay
            else LoopOverlay(digest, device="cuda:0", rank=arch["adapter_rank"], dtype=dtype)
        )
        model = Qwen4Model(pack, profile=args.hw_profile, overlay=overlay, config=hardware_file)
        verify_engine(model.native_engine)
        if args.mode == "rlvr":
            verify_engine(args.loop_engine, role="matched" if args.single_pass_adapter else "loop")
        tokenizer = pack_tokenizer(pack, args.basalt_source or model.expert_profile.parents[2])
        recipe = config["stage1_sft_warmup" if args.mode == "sft" else "stage2_nightly_rlvr"]
        if (
            not math.isfinite(recipe["lr"])
            or recipe["lr"] <= 0
            or not math.isfinite(recipe["anchor_kl_beta"])
            or recipe["anchor_kl_beta"] < 0
        ):
            raise ValueError("invalid learning rate or anchor penalty")
        opt = Optimizer(overlay, recipe["lr"])
        context = int(profile["seq_len"])
        if args.mode == "sft":
            steps = train_sft(
                model, tokenizer, opt, args, config, context, args.accum or profile["grad_accum_steps"], log
            )
        else:
            steps = train_rlvr(model, tokenizer, opt, args, config, context, log)
        overlay.save(args.out_overlay)
        reloaded = LoopOverlay.load(args.out_overlay, base_sha256=digest)
        if not all(torch.equal(v.cpu(), reloaded.state_dict()[k]) for k, v in overlay.state_dict().items()):
            raise RuntimeError("overlay checkpoint reload mismatch")
        log(
            dict(
                event="checkpoint",
                mode=args.mode,
                steps=steps,
                base_sha256=digest,
                profile=args.hw_profile,
                peak_reserved_bytes=[torch.cuda.max_memory_reserved(i) for i in (0, 1)],
                checkpoint=str(args.out_overlay),
            )
        )


if __name__ == "__main__":
    main()
