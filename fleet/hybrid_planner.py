from .llm_planner import LLMPlanner
from .planner import RulePlanner


class HybridPlanner:
    """Rules first; the LLM only for sentences the rules cannot handle."""
    def __init__(self):
        self.rules, self.llm = RulePlanner(), LLMPlanner()

    def plan(self, command, known):
        try:
            return self.rules.plan(command, known)
        except ValueError:
            return self.llm.plan(command, known)
