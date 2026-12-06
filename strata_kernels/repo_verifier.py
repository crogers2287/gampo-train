"""Run a recorded local repository patch task in a fresh network-isolated checkout."""

import json
import os
from pathlib import Path
import resource
import shutil
import subprocess
from tempfile import TemporaryDirectory


def _limits():
    for key, maximum in (
        (resource.RLIMIT_AS, 3 << 30),
        (resource.RLIMIT_FSIZE, 128 << 20),
        (resource.RLIMIT_CPU, 60),
        (resource.RLIMIT_NOFILE, 512),
    ):
        resource.setrlimit(key, (maximum, maximum))


def run_patch(task, patch):
    configs = json.loads(Path(os.environ["GAMPO_REPO_REGISTRY"]).read_text())
    spec = configs[task["repo_key"]]
    if (
        task["test_command"] not in spec["commands"]
        or task["revision"] not in spec["revisions"]
    ):
        raise ValueError("unregistered repository command or revision")
    command = task["test_command"]
    if not isinstance(command, list) or not all(
        isinstance(x, str) and x for x in command
    ):
        raise ValueError("expected a test argument vector")
    if not shutil.which("bwrap"):
        raise RuntimeError("repository judge requires bubblewrap")
    with TemporaryDirectory() as tmp:
        work = Path(tmp) / "work"
        subprocess.run(
            [
                "git",
                "clone",
                "--quiet",
                "--no-hardlinks",
                "--no-checkout",
                spec["path"],
                work,
            ],
            check=True,
        )
        subprocess.run(
            ["git", "-C", work, "checkout", "--quiet", "--detach", task["revision"]],
            check=True,
        )
        shutil.rmtree(work / ".git")
        wrap = [
            "bwrap",
            "--unshare-all",
            "--new-session",
            "--die-with-parent",
            "--clearenv",
            "--ro-bind",
            "/usr",
            "/usr",
            "--symlink",
            "usr/bin",
            "/bin",
            "--symlink",
            "usr/lib",
            "/lib",
            "--symlink",
            "usr/lib64",
            "/lib64",
            "--dev",
            "/dev",
            "--proc",
            "/proc",
            "--tmpfs",
            "/tmp",
            "--bind",
            str(work),
            "/work",
            "--chdir",
            "/work",
            "--setenv",
            "HOME",
            "/tmp",
            "--setenv",
            "PATH",
            "/usr/local/bin:/usr/bin",
            "--setenv",
            "LC_ALL",
            "C.UTF-8",
            "--setenv",
            "PYTEST_DISABLE_PLUGIN_AUTOLOAD",
            "1",
        ]
        # Only explicitly installed public package/toolchain directories enter the namespace.
        for src, dst in spec.get("tool_mounts", []):
            wrap.extend(["--ro-bind", src, dst])
        for key, value in spec.get("test_env", {}).items():
            wrap.extend(["--setenv", key, value])

        def run(args, data=None, capture=False):
            return subprocess.run(
                wrap + list(args),
                input=data,
                stdout=subprocess.PIPE if capture else subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=75,
                preexec_fn=_limits,
            )

        if run(["/usr/bin/true"]).returncode:
            raise RuntimeError("repository judge isolation unavailable")
        data = patch.encode()
        if len(data) > 262144 or not data.strip():
            return False
        stats = run(["git", "apply", "--numstat", "-z", "-"], data, True)
        names = [
            s.split(b"\t", 2)[-1].decode("utf-8")
            for s in stats.stdout.split(b"\0")
            if s
        ]
        if (
            stats.returncode
            or not names
            or not set(names) <= set(spec["editable_paths"])
        ):
            return False
        if run(["git", "apply", "--whitespace=nowarn", "-"], data).returncode:
            return False
        try:
            return run(command).returncode == 0
        except subprocess.TimeoutExpired:
            return False
