"""python -m fleet.evaluate rules llm   (scores planners on evals/commands.json)"""
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

from . import world
from .llm_planner import LLMPlanner
from .hybrid_planner import HybridPlanner
from .planner import RulePlanner

CASES = Path(__file__).parent.parent / "evals" / os.getenv("FLEET_CASES", "commands.json")
KNOWN = set(world.BOXES) | set(world.STATIONS)


def score(planner, cases) -> dict:
    ok, total, wrong_actions, latency, failures = Counter(), Counter(), 0, 0.0, []
    for case in cases:
        start = time.perf_counter()
        try:
            got = [[t.action, t.target] for t in planner.plan(case["command"], KNOWN)]
        except ValueError:
            got = None
        latency += time.perf_counter() - start
        total[case["category"]] += 1
        if got == case["expected"]:
            ok[case["category"]] += 1
        else:
            wrong_actions += got is not None   # the robot would do the wrong thing
            failures.append((case["command"], got))
    return {"accuracy": {c: f"{ok[c]}/{n}" for c, n in total.items()},
            "wrong_actions": wrong_actions,
            "mean_latency_s": latency / len(cases), "failures": failures}


def main() -> None:
    cases = json.loads(CASES.read_text())
    for name in sys.argv[1:] or ["rules"]:
        try:
            r = score({"rules": RulePlanner, "llm": LLMPlanner, "hybrid": HybridPlanner}[name](), cases)
        except RuntimeError as e:
            sys.exit(str(e))
        print(f"\n== {name} ==\naccuracy: {r['accuracy']}")
        print(f"wrong actions: {r['wrong_actions']}  mean latency: {r['mean_latency_s']:.2f} s")
        for command, got in r["failures"]:
            print(f"  FAIL {command!r} -> {got}")


if __name__ == "__main__":
    main()
