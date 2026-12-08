"""Send a fresh, measured retrieval request through an OpenAI-compatible route."""

import argparse
import json
import secrets
import time
from pathlib import Path

import requests
from tokenizers import Tokenizer

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("tokenizer", type=Path)
parser.add_argument("base_url", help="OpenAI-compatible API base ending in /v1")
parser.add_argument("model")
parser.add_argument("target", type=int, help="content token target, e.g. 1048192")
parser.add_argument("receipt", type=Path)
args = parser.parse_args()
tok = Tokenizer.from_file(str(args.tokenizer))
base, model, target, receipt = (
    args.base_url.rstrip("/"),
    args.model,
    args.target,
    args.receipt,
)
code = "JUNIPER-" + secrets.token_hex(4).upper()
opening = "You are reading an archive of routine dispatch notes. A single official registry entry gives the dispatch passphrase.\n"
needle = (
    "\nOFFICIAL REGISTRY ENTRY. The dispatch passphrase is "
    + code
    + ". End of official registry entry.\n"
)
query = "\nQuestion: What is the dispatch passphrase recorded in the official registry entry? Reply with the exact passphrase only."
filler = (
    " The evening ferry carried ordinary supplies. The station clerk verified the packing list, counted the boxes, and recorded the weather. No changes were required.\n"
    " A later note mentions that the north footpath was open for visitors. The gardener watered the orchard after lunch and returned the empty cart to the shed.\n"
)


def body(n):
    return opening + filler * (n // 3) + needle + filler * (n - n // 3) + query


unit = len(tok.encode(filler * 4, add_special_tokens=False).ids) - len(
    tok.encode(filler * 3, add_special_tokens=False).ids
)
n = max(1, (target - len(tok.encode(body(0)).ids)) // unit)
content = body(n)
tokens = len(tok.encode(content, add_special_tokens=False).ids)
if tokens < target - 90 or tokens > target:
    raise ValueError((tokens, target))
payload = {
    "model": model,
    "messages": [{"role": "user", "content": content}],
    "reasoning_effort": "none",
    "chat_template_kwargs": {"enable_thinking": False, "reasoning_effort": "none"},
    "temperature": 0,
    "max_tokens": 48,
    "stream": True,
    "stream_options": {"include_usage": True},
}
print("request", tokens, "content tokens", len(content), "characters", flush=True)
t = time.monotonic()
ttft = None
usage = {}
timings = {}
answer = ""
finish = None
reasoning = ""
with requests.post(
    base + "/chat/completions", json=payload, stream=True, timeout=(15, 7200)
) as r:
    if not r.ok:
        raise RuntimeError(f"HTTP {r.status_code} {r.text[:400]}")
    for row in r.iter_lines(chunk_size=1):
        if not row.startswith(b"data:"):
            continue
        data = row[5:].strip()
        if data == b"[DONE]":
            break
        obj = json.loads(data)
        if "error" in obj:
            raise RuntimeError(obj["error"])
        usage = obj.get("usage") or usage
        timings = obj.get("timings") or timings
        for c in obj.get("choices", []):
            delta = c.get("delta", {})
            word = delta.get("content") or ""
            thought = delta.get("reasoning_content") or ""
            if ttft is None and (word or thought):
                ttft = time.monotonic() - t
            answer += word
            reasoning += thought
            finish = c.get("finish_reason") or finish
result = {
    "model": model,
    "local_content_tokens": tokens,
    "usage": usage,
    "timings": timings,
    "first_token_seconds": ttft,
    "wall_seconds": time.monotonic() - t,
    "finish_reason": finish,
    "exact_retrieval": answer.strip() == code,
    "passed": bool(
        answer.strip() == code
        and usage.get("prompt_tokens", 0) >= tokens
        and finish == "stop"
    ),
}
print(json.dumps(result), flush=True)
Path(receipt).write_text(json.dumps(result, indent=2))
if not result["passed"]:
    print("answer", repr(answer[:180]), "reasoning_chars", len(reasoning))
    raise SystemExit(1)
