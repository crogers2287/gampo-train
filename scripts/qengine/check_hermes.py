"""Exercise the installed Hermes Agent's read_file tool against an inference route."""

import argparse
import json
import os
import secrets
import tempfile
import time
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base_url")
    parser.add_argument("model")
    parser.add_argument("receipt", type=Path)
    args = parser.parse_args()
    receipt = args.receipt.resolve()
    # Use a separate Hermes test profile. Its absolute path must survive a
    # possible managed-runtime re-exec during Hermes import.
    if not os.environ.get("HERMES_HOME"):
        parser.error("set HERMES_HOME to a dedicated test profile directory")
    from run_agent import AIAgent

    with tempfile.TemporaryDirectory(prefix="qengine-tool-") as root:
        os.environ["TERMINAL_CWD"] = root
        code = secrets.token_hex(12).upper()
        file = Path(root) / "dispatch.txt"
        file.write_text(code + "\n")
        agent = AIAgent(
            base_url=args.base_url,
            api_key="local",
            provider="custom",
            model=args.model,
            api_mode="chat_completions",
            enabled_toolsets=["file"],
            max_iterations=4,
            quiet_mode=True,
            skip_context_files=True,
        )
        start = time.monotonic()
        result = agent.run_conversation(
            "Use read_file on "
            + str(file)
            + " and reply with only the dispatch code from the file."
        )
        messages = result.get("messages", [])
        calls = {
            c["id"]
            for m in messages
            if m.get("role") == "assistant"
            for c in (m.get("tool_calls") or [])
            if c["function"]["name"] == "read_file"
        }
        matched = any(
            m.get("role") == "tool"
            and m.get("tool_call_id") in calls
            and code in str(m.get("content"))
            for m in messages
        )
        exact = (result.get("final_response") or "").strip() == code
        report = {
            "route": args.model,
            "read_file_called": bool(calls),
            "tool_result_contains_code": matched,
            "final_exact": exact,
            "passed": matched and exact,
            "elapsed_seconds": round(time.monotonic() - start, 3),
        }
        receipt.write_text(json.dumps(report, indent=2))
        print(json.dumps(report))
        if not report["passed"]:
            raise SystemExit("Hermes tool round trip failed")


if __name__ == "__main__":
    main()
