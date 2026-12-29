"""LLM planner using a local Ollama server. The model picks high-level steps;
this code validates them and expands them into robot tasks."""
import json
import os
import urllib.request

from .messages import Task

URL = "http://127.0.0.1:11434/api/chat"
DEFAULT_MODEL = "qwen3.5:4b"

SYSTEM = """You turn an operator's order to a warehouse robot into steps.
Boxes: {boxes}. Stations: {stations}.
Actions:
- deliver: the robot walks to the box, picks it up, walks to the station and
  puts it down. Never add a goto for any part of a delivery.
- goto: only when the operator asks the robot itself to visit a station.
  Set box to "none".
- reject: the order is impossible, unsafe, unclear or names something not listed.
  Set box and station to "none".
If the order says "a box" or "the box" without saying which one, reject it.
Keep the order in which things must happen.
Examples:
"transport the blue box to station b" -> one step: deliver blue_box station_b
"walk to station b, then haul the red box to a" -> goto station_b, deliver red_box station_a
"move both boxes to a" -> deliver red_box station_a, deliver blue_box station_a
"haul a box to station b" -> reject"""


def _ollama_chat(payload: dict) -> str:
    req = urllib.request.Request(URL, json.dumps(payload).encode(),
                                 {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=300) as r:
            return json.load(r)["message"]["content"]
    except OSError as e:
        raise RuntimeError(f"Ollama request failed (is 'ollama serve' running "
                           f"and the model pulled?): {e}") from e


class LLMPlanner:
    def __init__(self, model: str | None = None, chat=_ollama_chat):
        self.model = model or os.getenv("FLEET_MODEL", DEFAULT_MODEL)
        self.chat = chat

    def plan(self, command: str, known: set[str]) -> list[Task]:
        boxes = sorted(n for n in known if n.endswith("_box"))
        stations = sorted(n for n in known if n.startswith("station_"))
        step = {"type": "object", "required": ["action", "box", "station"],
                "properties": {
                    "action": {"enum": ["deliver", "goto", "reject"]},
                    "box": {"enum": boxes + ["none"]},
                    "station": {"enum": stations + ["none"]}}}
        reply = self.chat({
            "model": self.model, "stream": False, "think": False, "keep_alive": "30m",
            "options": {"temperature": 0, "seed": 0, "num_ctx": 2048},
            "format": {"type": "object", "required": ["steps"],
                       "properties": {"steps": {"type": "array", "items": step}}},
            "messages": [
                {"role": "system", "content": SYSTEM.format(
                    boxes=", ".join(boxes), stations=", ".join(stations))},
                {"role": "user", "content": command}]})
        try:
            steps = json.loads(reply)["steps"]
            tasks: list[Task] = []
            for s in steps:
                action, box, station = s["action"], s["box"], s["station"]
                if action == "deliver" and box in boxes and station in stations:
                    tasks += [Task("goto", box), Task("pick", box),
                              Task("goto", station), Task("place", station)]
                elif action == "goto" and station in stations:
                    tasks.append(Task("goto", station))
                else:
                    raise ValueError(f"Order rejected: '{command}'")
        except (KeyError, TypeError, json.JSONDecodeError) as e:
            raise ValueError(f"Unreadable model reply: {reply[:200]}") from e
        if not tasks:
            raise ValueError(f"Order rejected: '{command}'")
        return tasks
