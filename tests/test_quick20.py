import json
from pathlib import Path

import pytest

from eval.quick20 import final_integer
from eval.quick20_terminal import TASKS
from strata_kernels.qwen4_rollouts import rollout_engine


def test_registered_tasks_and_final_answer():
    p = json.loads(
        (Path(__file__).resolve().parents[1] / "eval/quick20.json").read_text()
    )
    assert len({q["row"] for q in p["aime"]}) == 16
    assert set(p["terminal"]) == TASKS and len(TASKS) == 4
    assert final_integer("I get 27.\nFinal: 007") == 7
    assert final_integer("work\n" + r"$\boxed{083}$") == 83
    assert final_integer("Final: 002\nCorrection\nFinal: 039") == 39
    assert final_integer("There are 39 candidates") is None
    assert final_integer("Final: 1039") is None
    assert final_integer("Final: -8") is None


def test_bare_loop_rejects_learned_weights(tmp_path):
    with pytest.raises(ValueError, match="no adapter"):
        with rollout_engine(
            "unused",
            "unused",
            "unused",
            "dual_5060ti_16gb",
            tmp_path / "weights",
            256,
            tmp_path / "log",
            bare_loop=True,
        ):
            pass


def test_live_scoreboard_only_counts_scored_trials(tmp_path):
    import os
    from eval.quick20_watch import scoreboard

    folder = tmp_path / "bare_loop"
    folder.mkdir()
    task = "2026-I-07"
    (folder / "activity.json").write_text(json.dumps(dict(
        phase="running", task=task, pid=os.getpid(), tokens=128, refill_tokens=96,
    )))
    (folder / (task + ".traj.json")).write_text('{"private": "partial output"}')
    snapshot = scoreboard(tmp_path)
    assert len(snapshot["tasks"]) == 20
    assert [arm["passes"] for arm in snapshot["arms"]] == [1, 2, 3]
    assert not any(arm["scores"] for arm in snapshot["arms"])
    assert snapshot["arms"][1]["refill_tokens"] == 96
    trial = dict(
        passed=False, tokens=2048, turns=1, hit_cap=True, parsed=False, text="private"
    )
    (folder / (task + ".json")).write_text(json.dumps(trial))
    snapshot = scoreboard(tmp_path)
    score = snapshot["arms"][1]["scores"][task]
    assert score["passed"] is False and score["limit"] and score["parsed"] is False
    assert "private" not in json.dumps(snapshot)


def test_scoreboard_distinguishes_compiler_errors_from_generation_failures():
    from eval.quick20_watch import failure_reason

    trial = dict(suite="terminal", passed=False, exit_status="LimitsExceeded",
                 verifier="/app/polyglot/main.py.c:6:20: error: undeclared identifier")
    assert failure_reason(trial) == "C compilation failed"
    assert failure_reason(trial | {"exit_status": "RepeatedOutput"}) == "Repeated output"
    assert failure_reason(trial | {"verifier": "1 failed: wrong Fibonacci output"}) == "Task checks failed"
    missing = "E       FileNotFoundError: [Errno 2] No such file or directory: '/app/out.txt'"
    assert failure_reason(trial | {"verifier": missing}) == "Grader could not find /app/out.txt"


def test_generation_continues_past_physical_window_until_eos():
    from eval.quick20_native import generate_until_eos

    calls = []
    expected = list(range(40, 91)) + [999]

    def generate(prompt, count, offset):
        assert len(prompt) + count == 16
        assert prompt[:3] == [1, 2, 3]
        calls.append(offset)
        return expected[offset : offset + count]

    tokens, windows = generate_until_eos([1, 2, 3], 24, {999}, generate)
    assert tokens == expected and windows == len(calls) and windows > 3


def test_target_third_pass_only_at_failures():
    from eval.quick20 import third_pass_selection

    ids = ["both_pass", "only_one_pass", "only_two_pass", "both_fail"]

    def rows(values):
        return [dict(id=i, passed=p) for i, p in zip(ids, values, strict=True)]

    first = rows([True, True, False, False])
    second = rows([True, False, True, False])
    chosen = third_pass_selection(ids, first, second)
    assert chosen["eligible"] == ids[1:] and chosen["skipped"] == ids[:1]
    assert not third_pass_selection(ids, rows([True] * 4), rows([True] * 4))["eligible"]
    with pytest.raises(ValueError):
        third_pass_selection(ids, first[:-1], second)


def test_operator_interruption_keeps_evidence_and_third_pass_eligibility(tmp_path):
    from eval.quick20 import third_pass_selection, verify_trajectory
    from eval.quick20_watch import scoreboard
    from strata_kernels.basalt_pin import file_sha256

    folder = tmp_path / "bare_loop"
    folder.mkdir()
    task = "polyglot-c-py"
    trace = folder / (task + ".traj.json")
    trace.write_text(json.dumps({"info": {
        "config": {"agent_type": "minisweagent.agents.default.DefaultAgent",
                   "environment_type": "minisweagent.environments.docker.DockerEnvironment"},
        "mini_version": "2.4.6",
    }}))
    stream = folder / (task + ".stream.jsonl")
    stream.write_text('{"prior_tokens": 50, "emitted": 128}\n')
    generation = folder / "generation.json"
    generation.write_text("{}")
    trial = dict(id=task, suite="terminal", passed=None, text=None, exit_status="OperatorInterrupted",
                 tokens=178, turns=2, hit_cap=False, harness_version="2.4.6", stream_sha256=file_sha256(stream),
                 trajectory_sha256=file_sha256(trace), generation_sha256=file_sha256(generation))
    (folder / (task + ".json")).write_text(json.dumps(trial))
    rules = {"harness_version": "2.4.6"}
    assert verify_trajectory(folder, trial, rules)["exit_status"] == "OperatorInterrupted"
    status = scoreboard(tmp_path)
    assert status["arms"][1]["scores"][task]["passed"] is None
    assert task in status["eligible"]
    assert third_pass_selection([task], [dict(id=task, passed=True)], [trial])["eligible"] == [task]
    stream.write_text('{"prior_tokens": 50, "emitted": 129}\n')
    with pytest.raises(ValueError):
        verify_trajectory(folder, trial, rules)


@pytest.mark.parametrize("stop", [248044, 248046])
@pytest.mark.parametrize("length", [2, 15])
def test_qwen_end_tokens_stop_even_at_window_boundary(stop, length):
    from eval.quick20 import PROTOCOL
    from eval.quick20_native import generate_until_eos, split_output

    ends = set(json.loads(PROTOCOL.read_text())["eos_token_ids"])

    def generate(prefix, count, offset):
        assert count == 15 and offset == 0
        return [5] * (length - 1) + [stop]

    ids, windows = generate_until_eos([3], 24, ends, generate)
    assert windows == 1
    assert split_output(ids, 10, 30, ends, False) == (
        [5] * (length - 1), dict(regular=length - 1, thinking=0, control=1)
    )


def test_engine_must_advertise_both_registered_qwen_end_tokens(tmp_path):
    from contextlib import nullcontext
    import sys

    for advertised in ("248044,248046", "248046"):
        engine = tmp_path / "engine"
        engine.write_text(
            f"#!{sys.executable}\n"
            f"print('INFO eos_ids={advertised}')\n"
            "print('READY 8192', flush=True)\n"
            "assert input() == 'QUIT'\n"
        )
        engine.chmod(0o700)
        expected = nullcontext() if "," in advertised else pytest.raises(RuntimeError, match="end tokens")
        with expected, rollout_engine(
            engine, "model", "profile", "dual_5060ti_16gb", None, 8192, tmp_path / "log",
            passes=1, expected_eos_ids={248046, 248044}
        ):
            pass


def test_token_accounting_and_out_of_range_submission():
    from eval.quick20_native import split_output
    from eval.quick20_watch import failure_reason

    visible, usage = split_output([10, 20, 21, 30, 12, 99], 10, 30, {99}, False)
    assert visible == [12]
    assert usage == {
        "thinking": 2,
        "regular": 1,
        "control": 3,
    }
    assert split_output([20, 21, 30, 12, 99], 10, 30, {99}, True) == (
        [12], dict(thinking=2, regular=1, control=2)
    )
    assert (
        failure_reason(dict(passed=False, parsed=False, text="Work\nFinal: 4421"))
        == "4421 · outside 000–999"
    )


@pytest.mark.parametrize("mode,temp,top_p,presence", [
    ("non-thinking", 0.7, 0.8, 1.5), ("thinking", 1.0, 0.95, 0.0),
])
def test_profile_reaches_native_sampler(mode, temp, top_p, presence):
    from io import StringIO
    from types import SimpleNamespace
    from eval.quick20 import PROTOCOL
    from strata_kernels.qwen4_rollouts import sample

    rules = json.loads(PROTOCOL.read_text())
    proc = SimpleNamespace(stdin=StringIO(), stdout=StringIO("P 7 -0.3\nT 7\nDONE 1\n"))
    assert sample(proc, [3, 4], 1, 818, **rules["sampling_profiles"][mode],
                  penalty_last_n=rules["penalty_last_n"]) == ([7], [-0.3])
    fields = proc.stdin.getvalue().split()
    assert fields[:2] == ["GEN", "1"] and fields[-1] == "3,4"
    assert dict(f.split("=") for f in fields[2:-1]) == dict(
        temperature=str(temp), top_p=str(top_p), top_k="20", min_p="0.0",
        penalty_present=str(presence), penalty_repeat="1.01", penalty_last_n="64",
        seed="818", logprobs="0",
    )


def test_frequency_penalty_reaches_basalt_with_the_requested_history():
    from io import StringIO
    from types import SimpleNamespace
    from eval.quick20_repetition import apply_penalty_overrides
    from strata_kernels.qwen4_rollouts import sample

    rules = {"sampling_profiles": {"non-thinking": {}}, "penalty_last_n": 64}
    args = SimpleNamespace(mode="non-thinking", penalty_last_n=512, frequency_penalty=0.1)
    apply_penalty_overrides(rules, args)
    proc = SimpleNamespace(stdin=StringIO(), stdout=StringIO("P 7 -0.3\nT 7\nDONE 1\n"))
    sample(proc, [3], 1, 818, **rules["sampling_profiles"][args.mode], penalty_last_n=rules["penalty_last_n"])
    assert {"penalty_freq=0.1", "penalty_last_n=512"} <= set(proc.stdin.getvalue().split())
    args.frequency_penalty = float("nan")
    with pytest.raises(ValueError, match="finite"):
        apply_penalty_overrides(rules, args)


def test_scoreboard_for_single_arm_sampling_replay(tmp_path):
    from eval.quick20_watch import scoreboard

    (tmp_path / "sampling.json").write_text(json.dumps({
        "tasks": ["polyglot-c-py"], "arms": ["bare_loop"], "penalty_last_n": 512,
        "sampling": {"frequency_penalty": 0.1},
    }))
    state = scoreboard(tmp_path)
    assert [arm["passes"] for arm in state["arms"]] == [2]
    assert state["tasks"] == ["polyglot-c-py"] and state["skipped"] == []


def test_run_rejects_mixed_sampling_results(tmp_path):
    import fcntl
    from types import SimpleNamespace
    from eval.quick20 import run

    args = SimpleNamespace(mode="non-thinking", out=tmp_path)
    with (tmp_path / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        with pytest.raises(ValueError, match="another driver"):
            run(args)
    old = tmp_path / "base"
    old.mkdir()
    (old / "generation.json").write_text("{}")
    with pytest.raises(ValueError, match="without a sampling configuration"):
        run(args)
    (tmp_path / "sampling.json").write_text('{"mode":"thinking"}')
    with pytest.raises(ValueError, match="different sampling configuration"):
        run(args)


@pytest.mark.parametrize("profile", ["dual_5060ti_16gb", "5060ti_16gb_plus_5070_12gb"])
def test_real_context_reaches_native_and_must_be_acknowledged(tmp_path, profile):
    import sys
    from eval.quick20 import PROTOCOL

    rules = json.loads(PROTOCOL.read_text())
    context = rules["context_by_hardware"][profile]
    engine = tmp_path / "engine"
    engine.write_text(
        f"#!{sys.executable}\nimport sys\n"
        f"assert sys.argv[sys.argv.index('--max-context')+1] == '{context}'\n"
        f"assert sys.argv[sys.argv.index('--prefill')+1] == '{rules['prefill_chunk']}'\n"
        "print('READY 8192 stop', flush=True)\n"
    )
    engine.chmod(0o700)
    with pytest.raises(RuntimeError, match=str(context)), rollout_engine(
        engine, "model", "profile", profile, None, context, tmp_path / "log",
        passes=1, read_chunk=rules["prefill_chunk"],
    ):
        pass


def test_paired_scoreboard_shows_only_requested_attempts(tmp_path):
    from eval.quick20_watch import scoreboard

    tasks = ["2026-I-09", "2026-I-11"]
    (tmp_path / "sampling.json").write_text(json.dumps(dict(tasks=tasks, arms=["base", "bare_loop"])))
    status = scoreboard(tmp_path)
    assert status["tasks"] == tasks and [a["passes"] for a in status["arms"]] == [1, 2]
    assert status["undecided"] == 0 and not status["eligible"]


def test_live_chunks_observe_same_tokens_as_final_generation():
    from io import StringIO
    from types import SimpleNamespace
    from strata_kernels.qwen4_rollouts import sample

    reply = "".join(f"P {i} -0.3\nT {i}\n" for i in range(130)) + "DONE 130\n"
    proc = SimpleNamespace(stdin=StringIO(), stdout=StringIO(reply))
    chunks = []
    ids, _ = sample(proc, [3], 130, 818, on_tokens=lambda n, part: chunks.append((n, part)))
    assert [n for n, _ in chunks] == [128, 130]
    assert chunks[0][1] + chunks[1][1] == ids


def test_repetition_guard_only_stops_sustained_consecutive_output():
    from eval.quick20_repetition import RepetitionGuard
    from eval.quick20_native import generate_until_eos

    passage = "".join(f"term {i} squared plus one. " for i in range(30))
    guard = RepetitionGuard()
    assert guard.observe(passage * 7) is None
    assert guard.observe(passage)["period_characters"] == len(passage)
    guard = RepetitionGuard()
    for i in range(200):
        assert guard.observe(f"{i}: " + passage) is None
    calls = []
    def partial(prompt, count, offset):
        calls.append(offset)
        return [3, 4, 5]
    assert generate_until_eos([1], 100, {99}, partial, stopped=lambda: True) == ([3, 4, 5], 1)
    assert calls == [0]


def test_guard_detects_a_second_large_copy_within_the_same_response(tmp_path):
    from eval.quick20_repetition import CONSECUTIVE_POLICY, MIN_COPY, RepetitionGuard, first_stream_repetition

    passage = "".join(f"entry {i} computes {i * i}\n" for i in range(600))[:MIN_COPY]
    interlude = "A different approach follows. "
    guard = RepetitionGuard()
    assert guard.observe(passage + interlude) is None
    assert guard.observe(passage[:-1]) is None
    hit = guard.observe(passage[-1:])
    assert hit == dict(kind="copied_passage", matched_characters=MIN_COPY,
                       distance_characters=len(passage) + len(interlude))
    old = RepetitionGuard(CONSECUTIVE_POLICY)
    assert old.observe(passage + interlude + passage) is None
    stream = tmp_path / "attempt.stream.jsonl"
    stream.write_text("\n".join(json.dumps(dict(prior_tokens=n, emitted=1024, excerpt=passage))
                                for n in (0, 1024)) + "\n")
    assert first_stream_repetition(stream) is None


def test_repetition_failure_keeps_last_call_usage_and_submits_no_answer(tmp_path):
    pytest.importorskip("minisweagent")
    from eval.quick20_mini import AnswerSheet, run_agent
    from eval.quick20 import verify_trajectory

    rules = json.loads((Path(__file__).resolve().parents[1] / "eval/quick20.json").read_text())
    def ask(messages, prior_tokens, deadline):
        return dict(text="Final: 123", tokens=2048, windows=1, stop_reason="repetition",
                    usage=dict(first_input=100, input_processed=100, regular=2048, thinking=0, control=0),
                    repetition=dict(period_characters=600, consecutive_copies=8))
    result = run_agent("Example", ask, rules, AnswerSheet(), tmp_path / "example.traj.json")
    assert result["exit_status"] == "RepeatedOutput" and result["text"] == ""
    assert result["turns"] == 1 and result["usage"]["regular"] == 2048
    assert verify_trajectory(tmp_path, result | dict(id="example", suite="aime"), rules)
    (tmp_path / "example.stream.jsonl").write_text(
        json.dumps(dict(prior_tokens=0, emitted=2048, excerpt="A changing response.")) + "\n"
    )
    with pytest.raises(ValueError, match="differs from the saved stream"):
        verify_trajectory(tmp_path, result | dict(id="example", suite="aime"), rules)


@pytest.mark.parametrize("partial", [0, 3])
def test_deadline_stops_even_a_silent_native_request_and_drains_before_next(partial):
    import subprocess
    import sys
    import time
    from strata_kernels.qwen4_rollouts import sample

    worker = """
import sys
assert input().startswith('GEN ')
for _ in range(int(sys.argv[1])):
    print('P 7 -0.25\\nT 7', flush=True)
assert input() == 'STOP'
print(f'DONE {sys.argv[1]} 1 0 0 cancel 0 0 0 0 0 0 0 0 0 0 0', flush=True)
for line in sys.stdin:
    if line.startswith('GEN '):
        print('P 9 -0.1\\nT 9\\nDONE 1 1 0 0 stop', flush=True)
        break
"""
    with subprocess.Popen([sys.executable, "-u", "-c", worker, str(partial)],
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as proc:
        try:
            reads = []
            deadline = time.monotonic() + 0.2
            ids, _ = sample(proc, [1], 1000, 818, deadline=deadline, on_prompt_read=reads.append)
            assert deadline <= time.monotonic() < deadline + 3
            assert ids == [7] * partial and reads == [0]
            assert sample(proc, [2], 1, 818)[0] == [9]
        finally:
            proc.kill()


def test_problem_deadline_is_shared_by_tool_calls_and_rejects_late_actions(tmp_path):
    pytest.importorskip("minisweagent")
    from types import SimpleNamespace
    from eval import quick20_mini as mini
    from eval.quick20 import PROTOCOL
    from eval.quick20_watch import failure_reason

    rules = json.loads(PROTOCOL.read_text())
    assert rules["problem_time_limit_seconds"] == 900
    deadlines, commands = [], []
    class Shell:
        config = SimpleNamespace(timeout=28)
        def serialize(self):
            return {"info": {"config": {"environment_type": "test-shell"}}}
        def get_template_vars(self):
            return {}
        def execute(self, action, timeout):
            commands.append(action["command"])
            assert 0 < timeout <= 28
            return {"output": "ok", "returncode": 0}

    def ask(messages, prior, deadline):
        deadlines.append(deadline)
        return dict(text="```bash\necho test\n```", tokens=5, windows=1,
                    stop_reason="timeout" if prior else "eos",
                    usage=dict(first_input=3, input_processed=3, regular=5, thinking=0, control=0))
    result = mini.run_agent("task", ask, rules, Shell(), tmp_path / "trace.json")
    assert len(deadlines) == 2 and deadlines[0] == deadlines[1]
    assert len(commands) == 1 and result["text"] == ""
    assert result["tokens"] == result["usage"]["regular"] == 10
    assert result["exit_status"] == "TimeExceeded"
    assert failure_reason(result | {"passed": False}) == "Time limit reached"


def test_deadline_kills_an_unresponsive_worker_and_keeps_emitted_tokens():
    import signal
    import subprocess
    import sys
    import time
    from strata_kernels.qwen4_rollouts import sample

    worker = "import time; input(); print('P 7 -0.25\\nT 7', flush=True); time.sleep(10)"
    with subprocess.Popen([sys.executable, "-u", "-c", worker], stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE, text=True) as proc:
        deadline = time.monotonic() + 0.2
        ids, _ = sample(proc, [1], 1000, 818, deadline=deadline)
        assert proc.returncode == -signal.SIGKILL and ids == [7]
        assert time.monotonic() < deadline + 5


def test_terminal_command_gets_only_remaining_time_and_late_submission_fails(monkeypatch):
    pytest.importorskip("minisweagent")
    from types import SimpleNamespace
    from eval import quick20_mini as mini
    clock = iter([100.25, 101.01])
    monkeypatch.setattr(mini, "time", SimpleNamespace(monotonic=lambda: next(clock)))
    def late_command(action, timeout):
        assert timeout == 0.75
        raise mini.Submitted({"role": "exit", "content": "finished"})
    env = SimpleNamespace(config=SimpleNamespace(timeout=28), execute=late_command)
    with pytest.raises(mini.TimeExceeded):
        mini.TimedEnvironment(env, 101).execute({"command": "test"})


@pytest.mark.parametrize("paired", [True, False])
def test_default_board_and_paired_replay_run_only_one_and_two_passes(tmp_path, monkeypatch, paired):
    import subprocess
    from types import SimpleNamespace
    from eval import quick20

    rules = json.loads(quick20.PROTOCOL.read_text())
    if not paired:
        subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
        subprocess.run(["git", "-c", "user.name=Test", "-c", "user.email=test@example.org",
                        "commit", "-qm", "fixture", "--allow-empty"], cwd=tmp_path, check=True)
        rules["terminal_revision"] = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=tmp_path, text=True).strip()
    dataset = tmp_path / "aime.jsonl"
    dataset.write_text('{"id": 9}\n')
    rules["aime_sha256"] = quick20.file_sha256(dataset)
    protocol = tmp_path / "protocol.json"
    protocol.write_text(json.dumps(rules))
    monkeypatch.setattr(quick20, "PROTOCOL", protocol)
    commands = tmp_path / "backends.json"
    commands.write_text(json.dumps({a["hardware"]: ["engine"] for a in rules["arms"].values()}))
    selected = ["2026-I-09", "2026-I-11"] if paired else [q["id"] for q in rules["aime"]] + list(rules["terminal"])

    def run_arm(arm, command, args, rules, data, ids):
        assert arm in ("base", "bare_loop") and ids == selected
        assert args.penalty_last_n == rules["penalty_last_n"] == 512
        rows = [dict(id=i, suite="aime", passed=arm == "base") for i in ids]
        stamp = dict(engine="test", stock_control=dict(ids=[1], lp=[-0.1]))
        return dict(rows=rows, stamp=stamp, vram={})

    monkeypatch.setattr(quick20, "run_arm", run_arm)
    out = tmp_path / "out"
    quick20.run(SimpleNamespace(out=out, mode="non-thinking", paired_aime=selected if paired else None,
                                penalty_last_n=512, aime=dataset, backend=commands,
                                terminal=tmp_path, python=tmp_path, pytest=tmp_path))
    result = json.loads((out / "result.json").read_text())
    assert json.loads((out / "sampling.json").read_text())["penalty_last_n"] == 512
    assert list(result["arms"]) == ["base", "bare_loop"]
    assert result["changes"]["one_to_two"]["lost"] == selected
    assert result["third_pass_selection"] is None
    assert not (out / "bare_loop_3").exists()
    from eval.quick20_watch import scoreboard
    assert [arm["passes"] for arm in scoreboard(out)["arms"]] == [1, 2]


def test_bare_three_pass_can_reserve_room_for_both_primary_gpu_stages(tmp_path):
    import sys
    from strata_kernels.qwen4_rollouts import rollout_engine

    engine = tmp_path / "engine"
    engine.write_text(
        f"#!{sys.executable}\nimport sys\n"
        "args = sys.argv[1:]\n"
        "assert args[args.index('--expert-cache')+1] == '2048'\n"
        "assert args[args.index('--vram-reserve-mib')+1] == '4096'\n"
        "assert args[args.index('--peer-reserve-mib')+1] == '4096'\n"
        "assert args[args.index('--max-context')+1] == '262144'\n"
        "print('READY 262144 stop', flush=True)\n"
        "assert input() == 'QUIT'\n"
    )
    engine.chmod(0o700)
    with rollout_engine(engine, "pack", "profile", "dual_5060ti_16gb", None, 262144,
                        tmp_path / "native.log", passes=3, bare_loop=True,
                        reserve_mib=4096, expert_cache_slots=2048):
        pass
