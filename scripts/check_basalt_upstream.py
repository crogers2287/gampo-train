"""Read-only upstream release, runtime drift and open performance-PR check using gh."""

import argparse
import json
from pathlib import Path
import re
import subprocess

REPO = "jesdga95/basalt"
PIN = Path(__file__).resolve().parents[1] / "native/basalt-upstream.json"
INTEREST = re.compile(
    r"qwen4|dflash|\bmtp\b|blackwell|nvfp4|layer split|expert (cache|reads)|multi-gpu", re.I
)


def gh(*args):
    return json.loads(subprocess.check_output(["gh", *args], text=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check", action="store_true", help="exit 1 when runtime or build inputs need review"
    )
    args = parser.parse_args()
    pin = json.loads(PIN.read_text())
    base = pin["build_revision"]
    head = gh("api", f"repos/{REPO}/commits/main")["sha"]
    compare = gh("api", f"repos/{REPO}/compare/{base}...{head}")
    files = [f["filename"] for f in compare["files"]]
    runtime = [f for f in files if not (f.startswith("docs/") or f in ("README.md", "CHANGELOG.md"))]
    # A truncated comparison cannot certify that the remaining paths were docs.
    needs_review = bool(runtime or len(files) >= 300 or compare["status"] not in ("ahead", "identical"))
    release = gh("api", f"repos/{REPO}/releases/latest")
    pulls = gh(
        "pr",
        "list",
        "-R",
        REPO,
        "--state",
        "open",
        "--limit",
        "1000",
        "--json",
        "number,title,headRefOid,updatedAt,isDraft,url",
    )
    relevant = [p for p in pulls if INTEREST.search(p["title"])]
    print(
        json.dumps(
            dict(
                build_revision=base,
                latest_main=head,
                latest_release=release["tag_name"],
                compare_url=compare["html_url"],
                commits_ahead=compare["ahead_by"],
                runtime_review_required=needs_review,
                runtime_files=runtime,
                open_prs=len(pulls),
                relevant_prs=relevant,
            ),
            indent=2,
        )
    )
    return int(args.check and needs_review)


if __name__ == "__main__":
    raise SystemExit(main())
