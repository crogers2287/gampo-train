"""Build two deterministic pre-fix checkouts for isolated patch-application canaries."""

import json
import os
from pathlib import Path
import subprocess
import sys


def prepare(directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    env = dict(
        os.environ,
        GIT_AUTHOR_NAME="Fixture",
        GIT_COMMITTER_NAME="Fixture",
        GIT_AUTHOR_EMAIL="fixture@localhost",
        GIT_COMMITTER_EMAIL="fixture@localhost",
        GIT_AUTHOR_DATE="2025-01-01T00:00:00Z",
        GIT_COMMITTER_DATE="2025-01-01T00:00:00Z",
        GIT_CONFIG_NOSYSTEM="1",
        GIT_CONFIG_GLOBAL=os.devnull,
    )
    registry = {}
    rows = []
    for name, func, expr, asserts in (
        (
            "bounds",
            "clamp(value, low, high)",
            "min(value, high)",
            "clamp(-4,1,9)==1 and clamp(12,1,9)==9 and clamp(3,1,9)==3",
        ),
        (
            "chunks",
            "blocks(items, size)",
            "[items[i:i+size] for i in range(0,len(items)-1,size)]",
            "blocks([1],2)==[[1]] and blocks([1,2,3],2)==[[1,2],[3]] and blocks([],2)==[]",
        ),
    ):
        work = directory / name
        if not work.exists():
            work.mkdir()

            def git(*args):
                return subprocess.run(
                    ["git", "-C", work, *args], check=True, env=env, capture_output=True
                )

            git("init", "--quiet", "--object-format=sha1")
            (work / "solution.py").write_text(f"def {func}:\n    return {expr}\n")
            (work / "test_solution.py").write_text(
                f"from solution import {func.split('(')[0]}\n\ndef test_behavior():\n    assert {asserts}\n"
            )
            git("add", "solution.py", "test_solution.py")
            git("commit", "--quiet", "-m", "pre-fix fixture")
        revision = subprocess.check_output(
            ["git", "-C", work, "rev-parse", "HEAD"], text=True
        ).strip()
        command = ["/usr/bin/python3", "-m", "pytest", "-q", "test_solution.py"]
        registry[name] = dict(
            path=str(work.resolve()),
            commands=[command],
            revisions=[revision],
            editable_paths=["solution.py"],
        )
        import pytest

        public_deps = Path(pytest.__file__).resolve().parents[1]
        if not public_deps.is_relative_to("/usr"):
            # Mount only the Python distributions needed to run pytest.
            import importlib.util

            registry[name]["tool_mounts"] = []
            for module in (
                "pytest",
                "_pytest",
                "pluggy",
                "packaging",
                "iniconfig",
                "pygments",
                "py",
            ):
                spec = importlib.util.find_spec(module)
                if spec is not None:
                    root = Path(spec.origin).resolve()
                    root = root.parent if spec.submodule_search_locations else root
                    registry[name]["tool_mounts"].append(
                        [
                            str(root),
                            "/deps/"
                            + (
                                module if spec.submodule_search_locations else root.name
                            ),
                        ]
                    )
            registry[name]["test_env"] = {"PYTHONPATH": "/deps"}
        rows.append(
            dict(
                task_id="canary/patch-" + name,
                prompt=f"The file solution.py contains exactly:\n\n"
                f"def {func}:\n    return {expr}\n\nFix it so that this assertion passes:\n{asserts}\n"
                "Return only a unified git diff editing solution.py, without Markdown.",
                chat=True,
                verifier_type="repo_patch",
                repo_key=name,
                revision=revision,
                test_command=command,
            )
        )
    path = directory / "registry.json"
    path.write_text(json.dumps(registry, indent=2) + "\n")
    return path, rows


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    args = p.parse_args()
    print(json.dumps(prepare(args.directory)[1], indent=2))
