"""Linux stdio judge. Each case runs in a fresh syscall-filtered Python worker."""

import ctypes
from decimal import Decimal, InvalidOperation
import errno
import importlib
import io
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import tempfile

_OUTPUT_CAP = 65536
# Allow ordinary single-threaded CPython computation and the three inherited
# streams. No file opens, network, process creation, exec or ptrace.
_ALLOWED = (
    "read",
    "write",
    "close",
    "fstat",
    "lseek",
    "brk",
    "mmap",
    "mremap",
    "munmap",
    "mprotect",
    "madvise",
    "clock_gettime",
    "gettimeofday",
    "futex",
    "getpid",
    "gettid",
    "rt_sigaction",
    "rt_sigprocmask",
    "rt_sigreturn",
    "sigaltstack",
    "getrandom",
    "exit",
    "exit_group",
)
_MODULES = (
    "__future__",
    "bisect",
    "collections",
    "copy",
    "datetime",
    "decimal",
    "fractions",
    "functools",
    "heapq",
    "itertools",
    "math",
    "operator",
    "random",
    "re",
    "statistics",
    "string",
    "typing",
)


def _restrict():
    # The return codes and explicit ABI are important. A missing filter is
    # an infrastructure error; the candidate has not run at this point.
    lib = ctypes.CDLL("libseccomp.so.2")
    lib.seccomp_init.argtypes = [ctypes.c_uint32]
    lib.seccomp_init.restype = ctypes.c_void_p
    lib.seccomp_syscall_resolve_name.argtypes = [ctypes.c_char_p]
    lib.seccomp_rule_add.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int, ctypes.c_uint]
    lib.seccomp_load.argtypes = [ctypes.c_void_p]
    lib.seccomp_release.argtypes = [ctypes.c_void_p]
    deny = 0x00050000 | errno.EPERM  # SCMP_ACT_ERRNO
    allow = 0x7FFF0000  # SCMP_ACT_ALLOW
    ctx = lib.seccomp_init(deny)
    if not ctx:
        raise RuntimeError("cannot initialize seccomp")
    try:
        for name in _ALLOWED:
            number = lib.seccomp_syscall_resolve_name(name.encode("ascii"))
            if number >= 0 and lib.seccomp_rule_add(ctx, allow, number, 0) != 0:
                raise RuntimeError(f"cannot add syscall {name}")
        if lib.seccomp_load(ctx) != 0:
            raise RuntimeError("cannot install seccomp")
    finally:
        lib.seccomp_release(ctx)


# LiveCodeBench provides contest helpers. Its final builtins import restores
# three-argument pow and other Python builtins shadowed by module star imports.
_LCB_IMPORT_ORDER = ("string", "re", "datetime", "collections", "heapq", "bisect", "copy",
                     "math", "random", "statistics", "itertools", "functools", "operator",
                     "io", "sys", "json", "builtins", "typing")


def _worker(ready_fd):
    code, stdin, output_cap, contest = json.load(sys.stdin)
    for name in _MODULES:
        importlib.import_module(name)
    sys.stdin = io.TextIOWrapper(io.BytesIO(stdin.encode("utf-8")), encoding="utf-8")
    resource.setrlimit(resource.RLIMIT_CPU, (2, 2))
    resource.setrlimit(resource.RLIMIT_AS, (256 << 20, 256 << 20))
    resource.setrlimit(resource.RLIMIT_FSIZE, (output_cap, output_cap))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    resource.setrlimit(resource.RLIMIT_NOFILE, (8, 8))
    namespace = {"__name__": "__main__"}
    if contest:
        for name in _LCB_IMPORT_ORDER:
            module = importlib.import_module(name)
            exports = getattr(module, "__all__", [k for k in vars(module) if not k.startswith("_")])
            namespace.update((k, getattr(module, k)) for k in exports)
            namespace[name] = module
        sys.setrecursionlimit(50000)
    _restrict()
    os.write(ready_fd, b"1")
    os.close(ready_fd)
    exec(compile(code, "<solution>", "exec"), namespace)


def output_matches(actual, expected, comparison):
    if comparison == "lines":
        return actual.splitlines() == expected.splitlines()
    if comparison == "json":
        try:
            return json.loads(actual) == json.loads(expected)
        except (ValueError, RecursionError):
            return False
    if comparison != "lcb":
        raise ValueError("unknown output comparison")
    got = [line.strip() for line in actual.strip().split("\n")]
    want = [line.strip() for line in expected.strip().split("\n")]
    if len(got) != len(want):
        return False
    for left, right in zip(got, want):
        if left != right:
            try:
                if list(map(Decimal, left.split())) != list(map(Decimal, right.split())):
                    return False
            except InvalidOperation:
                return False
    return True


def run_cases(code, cases, *, comparison="lines"):
    if not cases or any(
        not isinstance(c, dict)
        or not isinstance(c.get("stdin"), str)
        or not isinstance(c.get("stdout"), str)
        for c in cases
    ):
        raise ValueError("stdio tasks require at least one stdin/stdout pair")
    if not code.strip() or len(code.encode()) > 65536:
        return False
    for case in cases:
        output_cap = max(_OUTPUT_CAP, 2 * len(case["stdout"].encode()) + 4096)
        with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryFile() as output:
            # Only the one current input goes to the worker. Expected values
            # remain in the parent for the final stdout comparison.
            read_fd, write_fd = os.pipe()
            try:
                with subprocess.Popen(
                    [sys.executable, "-I", "-S", str(Path(__file__).resolve()), str(write_fd)],
                    stdin=subprocess.PIPE,
                    stdout=output,
                    stderr=subprocess.DEVNULL,
                    cwd=tmp,
                    env={"LC_ALL": "C.UTF-8"},
                    pass_fds=(write_fd,),
                ) as proc:
                    os.close(write_fd)
                    write_fd = -1
                    try:
                        proc.communicate(json.dumps([code, case["stdin"], output_cap, comparison in ("json","lcb")]).encode(), timeout=5)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait()
                    if os.read(read_fd, 1) != b"1":
                        raise RuntimeError("Python verifier isolation failed before candidate execution")
                    if proc.returncode:
                        return False
                output.seek(0)
                result = output.read(output_cap)
                if len(result) >= output_cap:
                    return False
                try:
                    if not output_matches(result.decode("utf-8"), case["stdout"], comparison):
                        return False
                except UnicodeDecodeError:
                    return False
            finally:
                os.close(read_fd)
                if write_fd >= 0:
                    os.close(write_fd)
    return True


if __name__ == "__main__":
    _worker(int(sys.argv[1]))
