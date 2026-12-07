"""Run the four fixed Terminal-Bench tasks and their original tests in isolated containers."""

from contextlib import contextmanager
import re
import subprocess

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
    from minisweagent.environments.docker import DockerEnvironment

    env = None
    try:
        env = DockerEnvironment(
            image=image,
            cwd="/app",
            run_args=flags,
            timeout=rules["terminal_command_seconds"] + 3,
            interpreter=[
                "timeout",
                "-k",
                "1",
                str(rules["terminal_command_seconds"]),
                "bash",
                "-c",
            ],
            forward_env=[],
            env={},
        )
        yield env, flags
    finally:
        if env is not None and env.container_id:
            docker("rm", "-f", env.container_id)
            env.container_id = None
        docker("volume", "rm", volume)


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


def run(task, rules, terminal, python, grader, ask, trace, on_grade=None, *, deadline=None):
    from eval.quick20_mini import run_agent

    instruction = (terminal / task / "instruction.md").read_text()
    with environment(rules, task, python) as (env, flags):
        result = run_agent(instruction, ask, rules, env, trace, deadline=deadline)
        if result["exit_status"] == "TimeExceeded":
            return dict(**result, passed=False, verifier="Problem time limit reached before submission")
        if result["exit_status"] == "RepeatedOutput":
            return dict(**result, passed=False, verifier="Stopped a repeated passage before submission")
        if on_grade is not None:
            on_grade()
        passed, log = grade(
            rules["terminal"][task]["config"], flags, terminal / task / "tests", grader
        )
    return dict(**result, passed=passed, verifier=log)
