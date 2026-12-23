import re

from .messages import Task

MOVE = re.compile(r"(?:bring|take|carry|move) (?:the )?(\w+) box to station (\w)")
GOTO = re.compile(r"(?:go|walk) to station (\w)")


class RulePlanner:
    """Understands two sentence shapes, chainable with 'then'."""
    def plan(self, command: str, known: set[str]) -> list[Task]:
        tasks: list[Task] = []
        for clause in re.split(r"\s*(?:,?\s*\bthen\b|;)\s*", command.lower().strip(" .")):
            if m := MOVE.fullmatch(clause):
                box, station = f"{m[1]}_box", f"station_{m[2]}"
                tasks += [Task("goto", box), Task("pick", box),
                          Task("goto", station), Task("place", station)]
            elif m := GOTO.fullmatch(clause):
                tasks.append(Task("goto", f"station_{m[1]}"))
            else:
                raise ValueError(f"I don't understand: '{clause}'")
        for t in tasks:
            if t.target not in known:
                raise ValueError(f"Unknown object: {t.target}")
        return tasks
