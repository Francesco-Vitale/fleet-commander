"""Messages shared by all layers. Units: metres, radians, seconds.
Positions are in the 'map' frame unless stated otherwise."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Pose2D:
    x: float
    y: float
    yaw: float
    stamp: float
    frame: str = "map"


@dataclass(frozen=True)
class Detection:
    name: str
    x: float
    y: float
    confidence: float
    stamp: float
    frame: str = "map"


@dataclass(frozen=True)
class VelocityCommand:
    """Body-frame command, the usual input of a walking policy."""
    vx: float = 0.0
    vy: float = 0.0
    wz: float = 0.0


@dataclass(frozen=True)
class Task:
    action: str          # "goto" | "pick" | "place"
    target: str
    robot_id: str = "r1"
