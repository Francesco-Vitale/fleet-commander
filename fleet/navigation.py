"""A* on an inflated grid, followed by a turn-then-walk controller."""
import heapq
import math

from . import world
from .messages import Pose2D, VelocityCommand

RES, MARGIN = 0.2, 0.35


def _free(cell, margin=MARGIN) -> bool:
    x, y = cell[0] * RES, cell[1] * RES
    xmin, xmax, ymin, ymax = world.BOUNDS
    if not (xmin + margin <= x <= xmax - margin and ymin + margin <= y <= ymax - margin):
        return False
    return not any(abs(x - cx) <= hx + margin and abs(y - cy) <= hy + margin
                   for cx, cy, hx, hy in world.SHELVES)


def _clear(cell, start, avoid) -> bool:
    """Stay out of each disc (x, y, r), but always allow moving away from it."""
    p = (cell[0] * RES, cell[1] * RES)
    return all(math.dist(p, (x, y)) >= min(r, math.dist(start, (x, y)))
               for x, y, r in avoid)


def plan_path(start, goal, margin=MARGIN, avoid=()) -> list[tuple[float, float]]:
    s = (round(start[0] / RES), round(start[1] / RES))
    g = (round(goal[0] / RES), round(goal[1] / RES))
    if not _free(s, margin):          # a robot can drift into the margin
        near = [(s[0] + i, s[1] + j) for i in range(-4, 5) for j in range(-4, 5)]
        s = min((c for c in near if _free(c, margin)),
                key=lambda c: math.dist(c, s), default=s)
    queue, parent, cost = [(0.0, s)], {s: None}, {s: 0.0}
    while queue:
        _, cur = heapq.heappop(queue)
        if cur == g:
            path = []
            while cur:
                path.append((cur[0] * RES, cur[1] * RES))
                cur = parent[cur]
            return path[::-1]
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                nxt = (cur[0] + dx, cur[1] + dy)
                if (dx, dy) == (0, 0) or not _free(nxt, margin) or not _clear(nxt, start, avoid):
                    continue
                new = cost[cur] + math.hypot(dx, dy)
                if new < cost.get(nxt, math.inf):
                    cost[nxt], parent[nxt] = new, cur
                    heapq.heappush(queue, (new + math.dist(nxt, g), nxt))
    raise RuntimeError(f"No path from {start} to {goal}")


def follow(pose: Pose2D, waypoint, speed=0.6, turn=2.0, gain=4.0,
           aligned=0.3) -> VelocityCommand:
    heading = math.atan2(waypoint[1] - pose.y, waypoint[0] - pose.x)
    err = math.atan2(math.sin(heading - pose.yaw), math.cos(heading - pose.yaw))
    wz = max(-turn, min(turn, gain * err))
    return VelocityCommand(vx=speed if abs(err) < aligned else 0.0, wz=wz)
