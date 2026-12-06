"""Run paired coding and format checks on native Basalt engines."""

import json
import os
from pathlib import Path
from .basalt_loader import BasaltExperts
from .basalt_pin import file_sha256, verify_engine
from .qwen4_rollouts import (
    completion,
    encode_prompt,
    pack_tokenizer,
    rollout_context,
    rollout_engine,
    sample,
    verify,
)
from .rsi_tasks import digest, read_jsonl, task_record


def load_suites(paths):
    tasks = []
    for suite, key in (("canary", "canary_suite"), ("holdout", "holdout_suite")):
        rows = [task_record(r) for r in read_jsonl(paths[key])]
        if not rows:
            raise ValueError(f"empty {suite}")
        tasks.extend((suite, t) for t in rows)
    if len({t["task_id"] for _, t in tasks}) != len(tasks):
        raise ValueError("duplicate evaluation task identity")
    return tasks


def plan(tasks, base_sha, seeds, decoding, mode="nightly"):
    return dict(
        mode=mode,
        base_sha256=base_sha,
        seeds=seeds,
        decoding=decoding,
        arms={},
        tasks=[
            dict(suite=s, task_id=t["task_id"], task_sha256=digest(t)) for s, t in tasks
        ],
    )


def score_arm(
    tasks,
    pack,
    engine,
    profile_path,
    hw,
    overlay,
    passes,
    seeds,
    decoding,
    folder,
    role,
    *,
    adapter=False,
):
    verify_engine(engine, role="matched" if adapter else "stock" if role == "stock" else "loop")
    tok = pack_tokenizer(pack, Path(profile_path).parents[2])
    encoded = [encode_prompt(tok, t) for _, t in tasks]
    cap = decoding["max_new_tokens"]
    room = rollout_context(max(map(len, encoded)), cap)
    journal = folder / (role + ".jsonl")
    arm = dict(
        base_sha256=pack.sha256(),
        overlay_sha256=file_sha256(overlay) if overlay else None,
        passes=passes,
        decoding=decoding,
        results=[],
    )
    opts = {"passes": passes}
    if adapter:
        opts["single_pass_adapter"] = True
    with (
        rollout_engine(
            engine,
            pack.file.name,
            profile_path,
            hw,
            overlay,
            room,
            folder / (role + ".log"),
            **opts,
        ) as proc,
        journal.open("x") as f,
    ):
        for (suite, task), prompt in zip(tasks, encoded):
            for seed in seeds:
                ids, lp = sample(
                    proc, prompt, cap, seed, temperature=decoding["temperature"]
                )
                emitted = len(ids)
                _, _, answer = completion(
                    tok,
                    ids,
                    lp,
                    eos=pack.metadata["tokenizer.ggml.eos_token_id"],
                    stop=task.get("stop"),
                )
                row = dict(
                    suite=suite,
                    task_id=task["task_id"],
                    task_sha256=digest(task),
                    seed=seed,
                    tokens=emitted,
                    passed=verify(task, answer),
                )
                f.write(
                    json.dumps(dict(**row, answer=answer), ensure_ascii=False) + "\n"
                )
                f.flush()
                arm["results"].append(row)
    return arm


def live_nightly(config, hw, current, candidate, folder):
    paths = config["paths"]
    settings = config["gating"]
    if paths.get("repo_registry"):
        os.environ["GAMPO_REPO_REGISTRY"] = str(Path(paths["repo_registry"]).resolve())
    tasks = load_suites(paths)
    seeds = settings.get("seeds", [818, 819])
    decoding = dict(
        temperature=settings.get("temperature", 0.2),
        max_new_tokens=settings.get("max_new_tokens", 512),
    )
    loop = Path(os.environ.get("GAMPO_LOOP_ENGINE") or paths["loop_engine"])
    stock = Path(
        os.environ.get("GAMPO_STOCK_ENGINE")
        or paths.get("stock_engine", loop.with_name("stock-basalt"))
    )
    profile_path = Path(
        os.environ.get("GAMPO_EXPERT_PROFILE") or paths["expert_profile"]
    )
    with BasaltExperts.open(paths["base_basalt"]) as pack:
        report = plan(tasks, pack.sha256(), seeds, decoding)
        for role, engine, overlay, n in (
            ("stock", stock, None, 1),
            ("current", loop, current, 2),
            ("candidate", loop, candidate, 2),
        ):
            report["arms"][role] = score_arm(
                tasks,
                pack,
                engine,
                profile_path,
                hw,
                overlay,
                n,
                seeds,
                decoding,
                folder,
                role,
            )
    return report
