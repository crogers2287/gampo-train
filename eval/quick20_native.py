"""Serve the registered reasoning-test arms over a private stdio connection."""

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from eval.run_3arm_eval import atomic, monitor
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


def encode_dialog(tokenizer, messages):
    tokens = []
    for m in messages:
        role = m["role"]
        if role not in ("system", "user", "assistant"):
            raise ValueError("unsupported agent message")
        tokens.extend(
            tokenizer.encode("<|im_start|>" + role + "\n", parse_special=True)
        )
        content = m["content"]
        if role == "system":
            content = "Reasoning effort is set to off.\n" + content
        tokens.extend(tokenizer.encode(content))
        tokens.extend(tokenizer.encode("<|im_end|>\n", parse_special=True))
    tokens.extend(
        tokenizer.encode("<|im_start|>assistant\n<think></think>", parse_special=True)
    )
    return tokens


def generate_until_eos(prompt, context, eos, generate):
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
        if not ids or len(ids) > count:
            raise RuntimeError("invalid native continuation length")
        output.extend(ids)
        windows += 1
        if ids[-1] == eos:
            return output, windows
        if len(ids) < count:
            raise RuntimeError(
                "Basalt stopped before EOS or the end of the context window"
            )


def output_usage(ids, open_think, close_think, eos):
    thinking = False
    counts = dict(thinking=0, regular=0, control=0)
    for token in ids:
        if token == open_think or token == close_think:
            thinking = token == open_think
            counts["control"] += 1
        elif token == eos:
            counts["control"] += 1
        else:
            counts["thinking" if thinking else "regular"] += 1
    return counts


def main(args):
    protocol = ROOT / "eval/quick20.json"
    rules = json.loads(protocol.read_text())
    arm = rules["arms"][args.arm]
    passes = arm["passes"]
    raw = passes > 1
    setup_status("Checking the frozen model file")
    with BasaltExperts.open(args.pack) as pack:
        if pack.sha256() != rules["base_sha256"]:
            raise ValueError("wrong base")
        tok = pack_tokenizer(pack, args.expert_profile.parents[2])
        (open_think,) = tok.encode("<think>", parse_special=True)
        (close_think,) = tok.encode("</think>", parse_special=True)
        args.out.mkdir(exist_ok=True, parents=True)
        profile = arm["hardware"]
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
                rules["context"],
                args.out / "stock.log",
                passes=1,
                stock_expert_kernels=True,
            ) as proc:
                setup_status("Running the stock practice question")
                ids, lp = sample(proc, control, 32, rules["seed"], 0)
                atomic(reference, dict(ids=ids, lp=lp, stock=stock))
        stamp = dict(
            arm=args.arm,
            passes=passes,
            hardware=profile,
            stock_control=json.loads(reference.read_text()),
            overlay=None,
            trained_parameters=0,
            expert_kernels="stock",
            engine=file_sha256(args.engine),
            stock=stock,
            base=rules["base_sha256"],
            protocol=file_sha256(protocol),
        )
        folder = args.out / args.arm
        folder.mkdir(exist_ok=True)
        setup_status(f"Loading the {passes}-pass model onto both GPUs")
        with (
            monitor(folder),
            rollout_engine(
                args.engine,
                args.pack,
                args.expert_profile,
                profile,
                None,
                rules["context"],
                log,
                passes=stamp["passes"],
                bare_loop=raw,
                stock_expert_kernels=True,
            ) as proc,
        ):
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
                prompt = encode_dialog(tok, req["messages"])
                if len(prompt) + 8 >= rules["context"]:
                    send(dict(overflow=len(prompt)))
                    continue
                eos = pack.metadata["tokenizer.ggml.eos_token_id"]

                processed_input = 0

                def generate(prefix, count, offset):
                    nonlocal processed_input
                    processed_input += len(prefix)
                    ids, _ = sample(
                        proc,
                        prefix,
                        count,
                        rules["seed"],
                        rules["temperature"],
                        progress=lambda n: send(dict(emitted=offset + n)),
                    )
                    return ids

                ids, windows = generate_until_eos(
                    prompt, rules["context"], eos, generate
                )
                send(
                    dict(
                        text=tok.decode(ids[:-1]),
                        tokens=len(ids),
                        stop_reason="eos",
                        windows=windows,
                        usage=dict(
                            input_processed=processed_input,
                            first_input=len(prompt),
                            **output_usage(ids, open_think, close_think, eos),
                        ),
                    )
                )
        send(dict(vram=json.loads((folder / "peak.json").read_text())))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ["pack", "engine", "stock", "expert-profile", "out"]:
        p.add_argument("--" + field, type=Path, required=True)
    p.add_argument("--arm", choices=["base", "bare_loop", "bare_loop_3"], required=True)
    main(p.parse_args())
