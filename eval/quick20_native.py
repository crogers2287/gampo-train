"""Serve the two registered reasoning-test arms over a private stdio connection."""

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
    completion,
    encode_prompt,
    pack_tokenizer,
    rollout_engine,
    sample,
)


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


def main(args):
    protocol = ROOT / "eval/quick20.json"
    rules = json.loads(protocol.read_text())
    raw = args.arm == "bare_loop"
    with BasaltExperts.open(args.pack) as pack:
        if pack.sha256() != rules["base_sha256"]:
            raise ValueError("wrong base")
        tok = pack_tokenizer(pack, args.expert_profile.parents[2])
        args.out.mkdir(exist_ok=True, parents=True)
        profile = rules["hardware"]
        log = args.out / (args.arm + ".log")
        log.write_text("")
        control = encode_prompt(
            tok,
            dict(chat=True, prompt="What is 6 plus 7? Answer with just the integer."),
        )
        reference = args.out / "control.json"
        stock = verify_engine(args.stock, role="stock")
        if not raw:
            with rollout_engine(
                args.stock,
                args.pack,
                args.expert_profile,
                profile,
                None,
                rules["context"],
                args.out / "stock.log",
                passes=1,
            ) as proc:
                ids, lp = sample(proc, control, 32, rules["seed"], 0)
                atomic(reference, dict(ids=ids, lp=lp, stock=stock))
        stamp = dict(
            arm=args.arm,
            passes=2 if raw else 1,
            overlay=None,
            trained_parameters=0,
            engine=file_sha256(args.engine),
            stock=stock,
            base=rules["base_sha256"],
            protocol=file_sha256(protocol),
        )
        folder = args.out / args.arm
        folder.mkdir(exist_ok=True)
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
            ) as proc,
        ):
            if raw:
                trace = log.read_text()
                if (
                    "using the second middle output directly" not in trace
                    or "2 passes, 2 independent middle verifier stages" not in trace
                ):
                    raise RuntimeError(
                        "bare runtime did not confirm both independent middle visits"
                    )
            else:
                ids, lp = sample(proc, control, 32, rules["seed"], 0)
                if json.loads(reference.read_text()) != dict(
                    ids=ids, lp=lp, stock=stock
                ):
                    raise ValueError(
                        "one-pass diagnostic engine differs from pinned stock"
                    )
            send(stamp)
            for line in sys.stdin:
                req = json.loads(line)
                if req == "quit":
                    break
                limit = req["limit"]
                if not 1 <= limit <= rules["aime_max_output_tokens"]:
                    raise ValueError("invalid generation budget")
                prompt = encode_dialog(tok, req["messages"])
                if len(prompt) + limit + 8 > rules["context"]:
                    send(dict(overflow=len(prompt)))
                    continue
                ids, lp = sample(
                    proc, prompt, limit, rules["seed"], rules["temperature"]
                )
                eos = pack.metadata["tokenizer.ggml.eos_token_id"]
                _, _, answer = completion(tok, ids, lp, eos=eos, stop=None)
                send(
                    dict(
                        text=answer,
                        tokens=len(ids),
                        hit_cap=len(ids) == limit and ids[-1] != eos,
                    )
                )
        send(dict(vram=json.loads((folder / "peak.json").read_text())))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for field in ["pack", "engine", "stock", "expert-profile", "out"]:
        p.add_argument("--" + field, type=Path, required=True)
    p.add_argument("--arm", choices=["base", "bare_loop"], required=True)
    main(p.parse_args())
