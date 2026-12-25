import json

import pytest

from fleet.evaluate import CASES, KNOWN, score
from fleet.llm_planner import LLMPlanner
from fleet.planner import RulePlanner


def fake(*steps):
    return LLMPlanner(chat=lambda _: json.dumps({"steps": [
        dict(zip(("action", "box", "station"), s)) for s in steps]}))


def test_delivery_is_expanded():
    tasks = fake(("deliver", "red_box", "station_b")).plan("x", KNOWN)
    assert [t.action for t in tasks] == ["goto", "pick", "goto", "place"]


@pytest.mark.parametrize("steps", [
    [], [("reject", "none", "none")], [("deliver", "green_box", "station_a")],
    [("goto", "none", "station_a"), ("reject", "none", "none")]])
def test_invalid_plans_never_reach_the_robot(steps):
    with pytest.raises(ValueError):
        fake(*steps).plan("x", KNOWN)


def test_garbage_reply_is_rejected():
    with pytest.raises(ValueError):
        LLMPlanner(chat=lambda _: "sure!").plan("x", KNOWN)


def test_rule_baseline_never_acts_wrongly():
    assert score(RulePlanner(), json.loads(CASES.read_text()))["wrong_actions"] == 0
