"""Serve the registered reasoning-test arms over a private stdio connection."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import sys
import signal
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from eval.run_3arm_eval import atomic, monitor
from eval.quick20_repetition import GUARD_POLICY, RepetitionGuard, apply_penalty_overrides
from strata_kernels.basalt_loader import BasaltExperts
from strata_kernels.basalt_pin import file_sha256, verify_engine
from strata_kernels.qwen4_rollouts import (
    encode_prompt,
    pack_tokenizer,
    rollout_engine,
    sample,
)


def setup_status(message):
    print("QUICK20 " + message, file=sys.stderr, flush=True)


def send(data):
    print(json.dumps(data, allow_nan=False), flush=True)


def encode_dialog(encoder, tokenizer, messages, thinking):
    segments = encoder.encode(
        messages, add_generation_prompt=True, enable_thinking=thinking
    )
    return [
        token
        for segment in segments
        for token in tokenizer.encode(segment.text, parse_special=segment.allow_special)
    ]


def generate_until_eos(prompt, context, eos_ids, generate, *, stopped=None):
    """Keep all emitted tokens. Refill a physical context window when necessary."""
    capacity = context - 8
    if len(prompt) >= capacity:
        raise ValueError("prompt occupies the entire native context")
    room = capacity - len(prompt)
    retained = room // 2
    output = []
    windows = 0
    while True:
        recent = output[-retained:] if retained else []
        prefix = prompt + recent
        count = capacity - len(prefix)
        ids = generate(prefix, count, len(output))
        if len(ids) > count:
            raise RuntimeError("invalid native continuation length")
        output.extend(ids)
        windows += 1
        if stopped is not None and stopped():
            return output, windows
        if ids and ids[-1] in eos_ids:
            return output, windows
        if len(ids) < count:
            raise RuntimeError(
                "Basalt stopped before EOS or the end of the context window"
            )


def split_output(ids, open_think, close_think, eos_ids, thinking):
    visible = []
    counts = dict(thinking=0, regular=0, control=0)
    for token in ids:
        if token == open_think or token == close_think:
            thinking = token == open_think
            counts["control"] += 1
        elif token in eos_ids:
            counts["control"] += 1
        else:
            counts["thinking" if thinking else "regular"] += 1
            if not thinking:
                visible.append(token)
    return visible, counts


def main(args):
    protocol = ROOT / "eval/quick20.json"
    rules = json.loads(protocol.read_text())
    apply_penalty_overrides(rules, args)
    sampling = rules["sampling_profiles"][args.mode]
    eos_ids = frozenset(rules["eos_token_ids"])
    thinking = args.mode == "thinking"
    arm = rules["arms"][args.arm]
    passes = arm["passes"]
    raw = passes > 1
    setup_status("Checking the frozen model file")
    with BasaltExperts.open(args.pack) as pack:
        if pack.sha256() != rules["base_sha256"]:
            raise ValueError("wrong base")
        source = args.expert_profile.parents[2]
        tok = pack_tokenizer(pack, source)
        sys.path.insert(0, str(source))
        from serve.models.qwen4_encoding import Qwen4ChatEncoder
        encoder = Qwen4ChatEncoder()
        (open_think,) = tok.encode("<think>", parse_special=True)
        (close_think,) = tok.encode("</think>", parse_special=True)
        args.out.mkdir(exist_ok=True, parents=True)
        profile = arm["hardware"]
        context = rules["context_by_hardware"][profile]
        reserve = rules["loop_reserve_mib"] if raw else None
        # GPU 0 hosts both the prelude and a middle stage. Bound the prelude's
        # cache separately: Basalt applies the same reserve to every split stage.
        expert_cache_slots = 2048 if passes == 3 else None
        log = args.out / (args.arm + ".log")
        log.write_text("")
        control = encode_prompt(
            tok,
            dict(chat=True, prompt="What is 6 plus 7? Answer with just the integer."),
        )
        reference = args.out / "control.json"
        stock = verify_engine(args.stock, role="stock")
        if passes in (1, 2) or not reference.exists():
            setup_status("Loading stock for the practice question")
            with rollout_engine(
                args.stock,
                args.pack,
                args.expert_profile,
                profile,
                None,
                context,
                args.out / "stock.log",
                passes=1,
                stock_expert_kernels=True,
                expected_eos_ids=eos_ids,
                read_chunk=rules["prefill_chunk"],
                short_read=rules["short_read_tokens"],
            ) as proc:
                setup_status("Running the stock practice question")
                ids, lp = sample(proc, control, 32, rules["seed"], 0)
                atomic(reference, dict(ids=ids, lp=lp, stock=stock))
        stamp = dict(
            arm=args.arm,
            passes=passes,
            hardware=profile,
            context=context,
            prefill_chunk=rules["prefill_chunk"],
            short_read_tokens=rules["short_read_tokens"],
            seed=rules["seed"],
            stock_control=json.loads(reference.read_text()),
            overlay=None,
            trained_parameters=0,
            placement="registered_middle" if raw else "stock",
            loop_reserve_mib=reserve,
            expert_kernels="stock",
            engine=file_sha256(args.engine),
            stock=stock,
            base=rules["base_sha256"],
            protocol=file_sha256(protocol),
            mode=args.mode,
            sampling=sampling,
            penalty_last_n=rules["penalty_last_n"],
        )
        if expert_cache_slots is not None:
            stamp["expert_cache_slots"] = expert_cache_slots
        folder = args.out / args.arm
        folder.mkdir(exist_ok=True)
        setup_status(f"Loading the {passes}-pass model onto both GPUs")
        def engine():
            return rollout_engine(
                args.engine,
                args.pack,
                args.expert_profile,
                profile,
                None,
                context,
                log,
                passes=stamp["passes"],
                bare_loop=raw,
                stock_placement=not raw,
                reserve_mib=reserve,
                expert_cache_slots=expert_cache_slots,
                stock_expert_kernels=True,
                expected_eos_ids=eos_ids,
                read_chunk=rules["prefill_chunk"],
                short_read=rules["short_read_tokens"],
            )

        with monitor(folder), ExitStack() as runtime:
            proc = runtime.enter_context(engine())
            if raw:
                trace = log.read_text()
                if (
                    f"using the raw output of middle pass {passes}; zero overlay parameters"
                    not in trace
                    or f"{passes} passes, {2 * (passes - 1)} independent middle verifier stages"
                    not in trace
                ):
                    raise RuntimeError(
                        "bare runtime did not confirm the independent middle visits"
                    )
            else:
                ids, lp = sample(proc, control, 32, rules["seed"], 0)
                observed = dict(ids=ids, lp=lp, stock=stock)
                atomic(args.out / "diagnostic-control.json", observed)
                if json.loads(reference.read_text()) != observed:
                    raise ValueError(
                        "one-pass diagnostic engine differs from pinned stock; "
                        "compare control.json and diagnostic-control.json"
                    )
                stamp["stock_control_sha256"] = file_sha256(reference)
            send(stamp)
            for line in sys.stdin:
                req = json.loads(line)
                if req == "quit":
                    break
                if req == "reload" and proc is None:
                    proc = runtime.enter_context(engine())
                    send(dict(ready=True))
                    continue
                remaining = min(req["remaining_seconds"], rules["problem_time_limit_seconds"])
                deadline = time.monotonic() + remaining
                prompt = encode_dialog(encoder, tok, req["messages"], thinking)
                if len(prompt) + 8 >= context:
                    send(dict(overflow=len(prompt)))
                    continue

                processed_input = 0
                guard = RepetitionGuard()
                repetition = None

                def record_input(count):
                    nonlocal processed_input
                    processed_input += count

                def generate(prefix, count, offset):
                    if time.monotonic() >= deadline:
                        return []
                    if offset:
                        send(dict(emitted=offset, refill_tokens=len(prefix)))
                    def observe(n, tokens):
                        nonlocal repetition
                        chunk = tok.decode(tokens)
                        event = dict(emitted=offset + n)
                        if req.get("observe", False):
                            event["excerpt"] = chunk
                        if repetition is None and tokens[-1] not in eos_ids:
                            repetition = guard.observe(chunk)
                            if repetition:
                                repetition.update(detected_at=offset + n, policy=GUARD_POLICY)
                                # The server reads STOP on a separate thread. Drain the
                                # outstanding tokens and DONE before the next question.
                                proc.stdin.write("STOP\n")
                                proc.stdin.flush()
                        send(event)

                    ids, _ = sample(
                        proc,
                        prefix,
                        count,
                        rules["seed"] + offset,
                        **sampling,
                        penalty_last_n=rules["penalty_last_n"],
                        on_tokens=observe,
                        deadline=deadline,
                        on_prompt_read=record_input,
                    )
                    return ids

                ids, windows = generate_until_eos(
                    prompt, context, eos_ids, generate,
                    stopped=lambda: repetition is not None or time.monotonic() >= deadline,
                )
                visible, usage = split_output(ids, open_think, close_think, eos_ids, thinking)
                stop_reason = "repetition" if repetition else "timeout" if time.monotonic() >= deadline else "eos"
                reload_needed = proc.poll() == -signal.SIGKILL and time.monotonic() >= deadline
                if reload_needed:
                    # Unwind the killed process without sending QUIT to a closed pipe.
                    error = TimeoutError("Basalt did not acknowledge STOP")
                    runtime.__exit__(type(error), error, None)
                    proc = None
                send(
                    dict(
                        text=tok.decode(visible) if stop_reason == "eos" else "",
                        tokens=len(ids),
                        stop_reason=stop_reason,
                        reload_needed=reload_needed,
                        repetition=repetition,
                        windows=windows,
                        usage=dict(
                            input_processed=processed_input,
                            first_input=len(prompt),
                            **usage,
                        ),
                    )
                )
        send(dict(vram=json.loads((folder / "peak.json").read_text())))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ["pack", "engine", "stock", "expert-profile", "out"]:
        p.add_argument("--" + field, type=Path, required=True)
    p.add_argument("--arm", choices=["base", "bare_loop", "bare_loop_3"], required=True)
    p.add_argument("--mode", choices=["non-thinking", "thinking"], default="non-thinking")
    p.add_argument("--frequency-penalty", type=float)
    p.add_argument("--penalty-last-n", type=int)
    main(p.parse_args())
