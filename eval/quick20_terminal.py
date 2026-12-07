"""Run the four fixed Terminal-Bench tasks and their original tests in isolated containers."""

from contextlib import contextmanager
import re
import subprocess
import tempfile
import time

TASKS = {"constraints-scheduling", "gcode-to-text", "circuit-fibsqrt", "polyglot-c-py"}


def docker(*args):
    return subprocess.check_output(["docker", *args], text=True).strip()


@contextmanager
def environment(rules, task, python):
    if task not in TASKS:
        raise ValueError("unknown terminal task")
    image = rules["terminal"][task]["config"]
    if docker("image", "inspect", "--format", "{{.Id}}", image) != image:
        raise ValueError("task image changed")
    volume = docker("volume", "create")
    flags = [
        "--network=none",
        "--cpus=1",
        "--memory=2g",
        "--pids-limit=160",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
        "--read-only",
        "--tmpfs",
        "/tmp:rw,exec,size=128m",
        "--mount",
        f"type=volume,src={volume},dst=/app",
        "--workdir",
        "/app",
    ]
    if task == "polyglot-c-py":
        flags += [
            "--mount",
            f"type=bind,src={python.resolve()},dst=/opt/python,readonly",
            "--env",
            "PATH=/opt/python/bin:/usr/local/bin:/usr/bin:/bin",
        ]
    container = None
    try:
        container = docker("run", "-d", *flags, image, "sleep", "infinity")
        yield container, flags
    finally:
        if container:
            subprocess.run(
                ["docker", "rm", "-f", container], check=True, stdout=subprocess.DEVNULL
            )
        docker("volume", "rm", volume)


def shell_command(container, source, seconds=25):
    # The command is delivered only to the task container on stdin.
    with tempfile.TemporaryFile() as out:
        inner = [
            "docker",
            "exec",
            "-i",
            container,
            "timeout",
            "-k",
            "1",
            str(seconds),
            "bash",
            "-s",
        ]
        # cap the returned terminal stream even if a command emits unbounded output
        with subprocess.Popen(
            inner,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        ) as p:
            p.stdin.write(source.encode())
            p.stdin.close()
            remaining = 5000
            while data := p.stdout.read(65536):
                if remaining:
                    fragment = data[:remaining]
                    out.write(fragment)
                    remaining -= len(fragment)
            p.wait()
        out.seek(0)
        return p.returncode, out.read().decode("utf8", errors="replace")


def grade(image, flags, tests, grader):
    command = [
        "docker",
        "run",
        "--rm",
        *flags,
        "--mount",
        f"type=bind,src={tests.resolve()},dst=/tests,readonly",
        "--mount",
        f"type=bind,src={grader.resolve()},dst=/grader,readonly",
        "--env",
        "PYTHONPATH=/grader",
        "--env",
        "PYTEST_DISABLE_PLUGIN_AUTOLOAD=1",
        "--env",
        "PYTHONDONTWRITEBYTECODE=1",
        image,
        "timeout",
        "-k",
        "2",
        "300",
        "python3",
        "-P",
        "-m",
        "pytest",
        "-q",
        "-p",
        "no:cacheprovider",
        "/tests/test_outputs.py",
    ]
    p = subprocess.run(
        command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=330
    )
    log = p.stdout.decode("utf8", errors="replace")
    if p.returncode not in (0, 1, 124, 137) or (
        p.returncode in (0, 1) and not re.search(r"\d+ (passed|failed)", log)
    ):
        raise RuntimeError("terminal verifier failed to run: " + log[-1800:])
    return p.returncode == 0, log[-1200:]


def run(task, rules, terminal, python, grader, ask, journal):
    instruction = (terminal / task / "instruction.md").read_text()
    prefix = (
        "You are operating a Linux shell in /app. Solve this task using the files in the shell. "
        "Reply with one fenced bash block to run, or with DONE once your output is saved. "
        "Each block runs in a fresh shell in /app; files persist. You have up to six turns.\n\n"
        + instruction
        + "\n\n"
    )
    history = []
    budget = rules["terminal_max_output_tokens"]
    cutoff = False
    start = time.monotonic()
    with environment(rules, task, python) as (container, flags):
        for _ in range(rules["terminal_max_turns"]):
            if (
                not budget
                or time.monotonic() - start > rules["terminal_time_limit_seconds"]
            ):
                cutoff = True
                break
            # Keep the original task and the most recent shell interactions within context.
            context = "\n".join(history)[-9000:]
            limit = min(budget, rules["terminal_max_tokens_per_turn"])
            response = ask(prefix + context + "\nYour next action:", limit)
            if "overflow" in response:
                response = ask(prefix + context[-2500:] + "\nYour next action:", limit)
            budget -= response["tokens"]
            text = response["text"]
            code = re.search(
                r"```(?:bash|sh|shell)?[ \t]*\n(.*?)```",
                text,
                re.DOTALL | re.IGNORECASE,
            )
            trace = dict(response=response)
            if code:
                status, output = shell_command(
                    container, code.group(1), rules["terminal_command_seconds"]
                )
                history.append(
                    f"Assistant:\n{text[-2500:]}\nTerminal (exit {status}):\n{output}"
                )
                trace.update(exit=status, stdout=output)
            elif re.search(r"(?mi)^\s*DONE[.!]?\s*$", text):
                journal.append(trace)
                break
            else:
                history.append(
                    "Your reply contained no complete shell block. Send one fenced bash block or DONE."
                )
            journal.append(trace)
        else:
            cutoff = True
        passed, log = grade(
            rules["terminal"][task]["config"], flags, terminal / task / "tests", grader
        )
    return dict(
        passed=passed,
        tokens=rules["terminal_max_output_tokens"] - budget,
        turns=len(journal),
        hit_cap=cutoff or budget == 0,
        verifier=log,
    )
