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
