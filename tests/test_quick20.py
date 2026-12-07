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
    from eval.quick20_watch import scoreboard

    folder = tmp_path / "bare_loop"
    folder.mkdir()
    task = "2026-I-07"
    (folder / (task + ".traj.json")).write_text('{"private": "partial output"}')
    snapshot = scoreboard(tmp_path)
    assert len(snapshot["tasks"]) == 20
    assert [arm["passes"] for arm in snapshot["arms"]] == [1, 2, 3]
    assert not any(arm["scores"] for arm in snapshot["arms"])
    trial = dict(
        passed=False, tokens=2048, turns=1, hit_cap=True, parsed=False, text="private"
    )
    (folder / (task + ".json")).write_text(json.dumps(trial))
    snapshot = scoreboard(tmp_path)
    score = snapshot["arms"][1]["scores"][task]
    assert score["passed"] is False and score["limit"] and score["parsed"] is False
    assert "private" not in json.dumps(snapshot)


def test_generation_continues_past_physical_window_until_eos():
    from eval.quick20_native import generate_until_eos

    calls = []
    expected = list(range(40, 91)) + [999]

    def generate(prompt, count, offset):
        assert len(prompt) + count == 16
        assert prompt[:3] == [1, 2, 3]
        calls.append(offset)
        return expected[offset : offset + count]

    tokens, windows = generate_until_eos([1, 2, 3], 24, 999, generate)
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


def test_token_accounting_and_out_of_range_submission():
    from eval.quick20_native import output_usage
    from eval.quick20_watch import failure_reason

    assert output_usage([10, 20, 21, 30, 12, 99], 10, 30, 99) == {
        "thinking": 2,
        "regular": 1,
        "control": 3,
    }
    assert (
        failure_reason(dict(passed=False, parsed=False, text="Work\nFinal: 4421"))
        == "4421 · outside 000–999"
    )
