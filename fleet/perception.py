import random

from . import world
from .messages import Detection


class GroundTruthPerception:
    """Reads the simulator and adds noise. Replace with a camera pipeline later."""
    def __init__(self, robot, noise_std: float = 0.02, seed: int = 0):
        self.robot, self.noise, self.rng = robot, noise_std, random.Random(seed)

    def detect(self) -> dict[str, Detection]:
        truth = {n: self.robot.object_xy(n) for n in world.BOXES} | world.STATIONS
        return {n: Detection(n, x + self.rng.gauss(0, self.noise),
                             y + self.rng.gauss(0, self.noise), 1.0, self.robot.time)
                for n, (x, y) in truth.items()}
