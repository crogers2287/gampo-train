"""Text generation and deterministic verifiers for Qwen4 GRPO trajectories."""

import ast
from contextlib import contextmanager
import importlib.util
import json
import math
import operator
import os
from pathlib import Path
import subprocess
import threading
import time


def pack_tokenizer(pack, basalt_source):
    path = Path(basalt_source) / "tools/tokenizer.py"
    spec = importlib.util.spec_from_file_location("gampo_basalt_tokenizer", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Tokenizer.from_metadata(pack.metadata)


def encode_prompt(tokenizer, task):
    if not task.get("chat"):
        return tokenizer.encode(task["prompt"])
    # Pinned Basalt qwen4_golden.json, one user turn, reasoning effort off.
    prefix = "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\n"
    suffix = "<|im_end|>\n<|im_start|>assistant\n<think></think>"
    return tokenizer.encode(prefix, parse_special=True) + tokenizer.encode(task["prompt"]) + tokenizer.encode(suffix, parse_special=True)


def rollout_context(prompt_tokens, max_new_tokens):
    # The pinned Basalt serve admission check reserves eight positions after the reply.
    return max(256, prompt_tokens + max_new_tokens + 8)


@contextmanager
def rollout_engine(engine, pack, expert_profile, profile, overlay, context, log, *, passes=2,
                   single_pass_adapter=False, bare_loop=False, stock_expert_kernels=False,
                   expected_eos_ids=None, read_chunk=None, stock_placement=False, reserve_mib=None, short_read=None,
                   peer_reserve_mib=None, expert_cache_slots=None):
    env = os.environ.copy()
    env.pop("GAMPO_TRAIN_IO", None)
    env.pop("GAMPO_REPLAY_TAPE", None)
    env.pop("GAMPO_MIDDLE_ON_GPU1", None)
    if stock_expert_kernels:
        env.pop("GAMPO_GROUPED_NVFP4", None)
    else:
        env["GAMPO_GROUPED_NVFP4"] = "1"
    if profile == "5060ti_16gb_plus_5070_12gb" and not stock_placement:
        env["GAMPO_MIDDLE_ON_GPU1"] = "1"
    flags = [
        str(engine),
        "--serve",
        "--model",
        str(pack),
        "--gpu",
        "0,1",
        "--gpu-mode",
        "split",
        "--diag-gpu-cut",
        "20",
        "--max-context",
        str(context),
        "--prompt-cache",
        "0",
        "--short-read",
        str(short_read or read_chunk or context),
        "--prefill",
        str(read_chunk or context),
        "--spec",
        "0",
        "--expert-profile",
        str(expert_profile),
    ]
    if reserve_mib is not None:
        peer = reserve_mib if peer_reserve_mib is None else peer_reserve_mib
        flags.extend(["--vram-reserve-mib", str(reserve_mib), "--peer-reserve-mib", str(peer)])
    if expert_cache_slots is not None:
        flags.extend(["--expert-cache", str(expert_cache_slots)])
    if single_pass_adapter:
        if passes != 1 or overlay is None:
            raise ValueError("single-pass adapter requires a T=1 overlay")
        flags.append("--single-pass-adapter")
    if bare_loop:
        if passes not in (2, 3) or overlay is not None or single_pass_adapter:
            raise ValueError("a bare loop requires two or three passes and no adapter")
        flags.extend(["--bare-loop", "--loop-passes", str(passes)])
    elif overlay is not None:
        flags.extend(["--loop-overlay", str(overlay), "--loop-passes", str(passes)])
    elif passes != 1:
        raise ValueError("extra passes require a saved overlay")
    with open(log, "a") as err:
        proc = subprocess.Popen(
            flags, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err, env=env, text=True, bufsize=1
        )
        try:
            advertised_eos = set()
            for line in proc.stdout:
                if expected_eos_ids is not None and line.startswith("INFO eos_ids="):
                    advertised_eos = {int(value) for value in line.split("=", 1)[1].strip().split(",") if value}
                if line.startswith("READY "):
                    if read_chunk is not None and int(line.split()[1]) != context:
                        raise RuntimeError(f"Basalt did not open the requested {context}-token context")
                    break
            else:
                raise RuntimeError(f"Basalt failed to start; see {log}")
            if expected_eos_ids is not None and advertised_eos != set(expected_eos_ids):
                raise RuntimeError(f"Basalt reported different end tokens: {sorted(advertised_eos)}")
            yield proc
            proc.stdin.write("QUIT\n")
            proc.stdin.flush()
            if proc.wait(timeout=60):
                raise RuntimeError(f"Basalt failed at shutdown; see {log}")
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
            proc.stdin.close()
            proc.stdout.close()


@contextmanager
def _generation_deadline(proc, deadline):
    if deadline is None:
        yield None
        return
    done = threading.Event()
    forced = threading.Event()

    def stop_at_deadline():
        if done.wait(max(0, deadline - time.monotonic())):
            return
        # Basalt clears stale STOPs when it admits GEN. Retry until DONE, even
        # when the deadline coincides with admission or there is no output yet.
        while not done.is_set():
            if time.monotonic() >= deadline + 2:
                forced.set()
                proc.kill()
                proc.wait()
                return
            try:
                os.write(proc.stdin.fileno(), b"STOP\n")
            except OSError:
                return
            done.wait(0.25)

    watchdog = threading.Thread(target=stop_at_deadline)
    watchdog.start()
    try:
        yield forced
    finally:
        done.set()
        watchdog.join()


def sample(proc, prompt_ids, count, seed, temperature=1.0, *, top_p=1, top_k=0,
           min_p=0.0, presence_penalty=0.0, repetition_penalty=1.0, frequency_penalty=0.0, penalty_last_n=0,
           progress=None, on_tokens=None, deadline=None, on_prompt_read=None):
    if not prompt_ids or count < 1 or not 0 <= temperature <= 2:
        raise ValueError("invalid prompt, generation length or temperature")
    if not (0 < top_p <= 1 and type(top_k) is int and top_k >= 0 and 0 <= min_p <= 1
            and math.isfinite(presence_penalty) and math.isfinite(repetition_penalty) and math.isfinite(frequency_penalty)
            and repetition_penalty > 0 and type(penalty_last_n) is int and 0 <= penalty_last_n <= 4096):
        raise ValueError("invalid Basalt sampling filter or penalty")
    if not penalty_last_n and (presence_penalty != 0 or repetition_penalty != 1 or frequency_penalty != 0):
        raise ValueError("active penalties require a nonempty history window")
    ids = ",".join(map(str, prompt_ids))
    frequency = f"penalty_freq={frequency_penalty} " if frequency_penalty else ""
    proc.stdin.write(
        f"GEN {count} temperature={temperature} top_p={top_p} top_k={top_k} min_p={min_p} "
        f"penalty_present={presence_penalty} penalty_repeat={repetition_penalty} "
        f"{frequency}penalty_last_n={penalty_last_n} seed={seed} logprobs=0 {ids}\n"
    )
    proc.stdin.flush()
    with _generation_deadline(proc, deadline) as forced:
        return _read_sample(proc, count, progress, on_tokens, deadline, on_prompt_read, forced)


def _read_sample(proc, count, progress, on_tokens, deadline, on_prompt_read, forced):
    tokens, logprobs = [], []
    pending = None
    for line in proc.stdout:
        fields = line.split()
        if not fields:
            continue
        if fields[0] == "P":
            if pending is not None:
                raise RuntimeError("missing token for Basalt log probability")
            pending = int(fields[1]), float(fields[2])
        elif fields[0] == "T":
            token = int(fields[1])
            if pending is None or pending[0] != token or not math.isfinite(pending[1]) or pending[1] > 1e-5:
                raise RuntimeError(f"inconsistent sampled log probability for token {token}")
            tokens.append(token)
            if on_tokens is not None and len(tokens) % 128 == 0:
                on_tokens(len(tokens), tokens[-128:])
            if progress is not None and len(tokens) % 128 == 0:
                progress(len(tokens))
            logprobs.append(pending[1])
            pending = None
        elif fields[0] == "DONE":
            cancelled = (deadline is not None and time.monotonic() >= deadline
                         and len(fields) > 5 and fields[5] == "cancel")
            if pending or len(tokens) > count or (not tokens and not cancelled):
                raise RuntimeError("incomplete Basalt trajectory")
            if on_prompt_read is not None:
                on_prompt_read(int(fields[8]) + int(fields[14]))
            if on_tokens is not None and len(tokens) % 128:
                on_tokens(len(tokens), tokens[-(len(tokens) % 128):])
            return tokens, logprobs
        elif fields[0] == "ERR":
            raise RuntimeError(line.rstrip())
    if forced is not None and forced.is_set():
        if on_tokens is not None and len(tokens) % 128:
            on_tokens(len(tokens), tokens[-(len(tokens) % 128):])
        return tokens, logprobs
    raise RuntimeError("Basalt exited during generation")


# This small coding verifier interprets integer expressions. Model text never enters
# a host shell or Python eval. Every case tests the generated expression on a new x.
_BINARY = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.BitAnd: operator.and_,
    ast.BitOr: operator.or_,
    ast.BitXor: operator.xor,
}
_UNARY = {ast.USub: operator.neg, ast.UAdd: operator.pos, ast.Invert: operator.invert}


def _integer(node, x):
    if isinstance(node, ast.Name) and node.id == "x":
        value = x
    elif isinstance(node, ast.Constant) and type(node.value) is int:
        value = node.value
    elif isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
        value = _BINARY[type(node.op)](_integer(node.left, x), _integer(node.right, x))
    elif isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
        value = _UNARY[type(node.op)](_integer(node.operand, x))
    else:
        raise ValueError("unsupported integer expression")
    if value.bit_length() > 128:
        raise ValueError("integer exceeds verifier bound")
    return value


def verify(task, text):
    kind = task["verifier_type"]
    if kind == "lcb_python":
        from eval.lcb_hard import judge
        return judge(task, text)
    if kind == "repo_patch":
        from .repo_verifier import run_patch
        return run_patch(task, text)
    if kind == "python_stdio":
        from .python_verifier import run_cases

        return run_cases(text, task["cases"])
    if kind == "exact_text":
        return text.strip() == task["expected"]
    if kind == "json_schema":
        import jsonschema
        schema = task["schema"]
        def external_ref(v):
            if isinstance(v, dict):
                return any(k in ("$ref", "$dynamicRef") and not str(x).startswith("#") or external_ref(x) for k,x in v.items())
            return isinstance(v,list) and any(external_ref(x) for x in v)
        if external_ref(schema):
            raise ValueError("external schema reference in task")
        jsonschema.Draft202012Validator.check_schema(schema)
        try:
            value = json.loads(text)
        except (ValueError, RecursionError):
            return False
        return jsonschema.Draft202012Validator(schema).is_valid(value)
    if kind == "json_value":
        if "expected" not in task:
            raise ValueError("JSON task needs an expected value")
        try:
            value = json.loads(text)
        except (ValueError, RecursionError):
            return False
        return json.dumps(value, sort_keys=True) == json.dumps(task["expected"], sort_keys=True)
    if kind != "python_integer_expression":
        raise ValueError(f"unknown verifier {kind!r}")
    cases = task["cases"]
    if not cases or any(
        len(pair) != 2 or any(type(n) is not int or n.bit_length() > 128 for n in pair) for pair in cases
    ):
        raise ValueError("expected integer input/output cases")
    expression = text.strip()
    if not expression or len(expression) > 512:
        return False
    try:
        node = ast.parse(expression, mode="eval")
        if sum(1 for _ in ast.walk(node)) > 64:
            return False
        return all(_integer(node.body, x) == y for x, y in cases)
    except (ArithmeticError, SyntaxError, ValueError, RecursionError):
        return False


def completion(tokenizer, tokens, logprobs, *, eos, stop):
    # Include the token that emitted the delimiter in the policy action. Text
    # after that delimiter is outside this task's response, even for a merged token.
    if stop is not None and (not isinstance(stop, str) or not stop):
        raise ValueError("expected a nonempty stop string")
    for end, token in enumerate(tokens, 1):
        if token == eos:
            return tokens[:end], logprobs[:end], tokenizer.decode(tokens[: end - 1])
        if stop:
            text = tokenizer.decode(tokens[:end])
            if stop in text:
                return tokens[:end], logprobs[:end], text.partition(stop)[0]
    return tokens, logprobs, tokenizer.decode(tokens)
