# fleet-commander

Natural-language missions for a (future) fleet of humanoid robots. CPU only, free tools.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q
python -m fleet "bring the red box to station b" --view
python -m fleet "take the blue box to station a then go to station b"
```

## Architecture
command -> Planner -> Task list -> Executor -> Robot (velocity, pick, place)
                                      ^
                                  Perception

Contracts are in `fleet/interfaces.py`, messages in `fleet/messages.py`.

## Current limits
- Robot motion is kinematic: no walking gait, balance or contact dynamics.
- Perception reads simulator truth with noise.
- The planner is rule-based; one robot; static, known map.
- `sim.py` pick/place and `object_xy` are simulator shortcuts.

## Roadmap
1. LLM planner (same `plan()` contract, output validated as here)
2. Walking policy on a Unitree G1 model
3. ROS 2 adapter for `Robot` and `Perception`
4. Several robots and task allocation
5. Camera perception and SLAM
