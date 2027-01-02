# fleet-commander

Natural-language missions for a (future) fleet of humanoid robots. CPU only, free tools.

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q
python -m fleet "bring the red box to station b" --view
python -m fleet "take the blue box to station a then go to station b"
```

## Planners

| Planner | What it does |
|---|---|
| `rules` (default) | Instant, understands two sentence shapes |
| `llm` | A local model turns the order into steps, which the code validates |
| `hybrid` | Rules first, the model only for what the rules cannot handle |

`llm` and `hybrid` need [Ollama](https://ollama.com) running locally with the model pulled
(`ollama pull qwen3.5:4b`). Set `FLEET_MODEL` to try another model.

```bash
python -m fleet "station B needs the blue box" --planner hybrid
python -m fleet.evaluate rules hybrid
FLEET_CASES=heldout.json python -m fleet.evaluate rules hybrid
```

## Results

Correct plans, on an i7-7700HQ laptop with 8 GB RAM and a GTX 1060 (6 GB).

| Planner | Development set (16) | Held-out set (7) | Wrong actions |
|---|---|---|---|
| rules | 10 | 4 | 0 |
| hybrid, qwen3.5:4b on CPU | 16 | 6 | 0 |
| hybrid, qwen3.5:4b on GPU | 15 | 6 | 0 |

The prompt was developed against the first set, so the held-out score is the fairer one.
Both sets are small. Mean hybrid latency is about 15 s on CPU and 2 s on GPU, excluding model loading.
The same model and prompt can answer differently on CPU and GPU.
A wrong action means the robot would have done something not asked for.

## Architecture

```
command -> Planner -> Task list -> Executor -> Robot (velocity, pick, place)
                                      ^
                                  Perception
```

Contracts are in `fleet/interfaces.py`, messages in `fleet/messages.py`.

## Current limits
- Robot motion is kinematic: no walking gait, balance or contact dynamics.
- Perception reads simulator truth with noise.
- One robot; static, known map.
- `sim.py` pick/place and `object_xy` are simulator shortcuts.

## Roadmap
1. LLM planner: first version done; grow the held-out command set
2. Walking on a Unitree G1: runs standalone; connect it to missions (next)
3. ROS 2 adapter: done (Jazzy)
4. Several robots and task allocation: first version done (central coordinator)
5. Camera perception and SLAM

## G1 walking (standalone)

Unitree's pretrained policy (BSD-3-Clause) with physics, run in NumPy.

```bash
bash scripts/fetch_g1.sh
python -m fleet.walk --view --vx 0.4 --wz 0.4
```

The mission pipeline still uses the kinematic robot.

## ROS 2 (Jazzy)

In two terminals with ROS sourced:

```bash
python -m fleet.ros2_bridge --view
python -m fleet "bring the red box to station b" --robot ros2
```

## Two robots

`python -m fleet.multi "bring the red box to station b then bring the blue box to station a" --view`

Deliveries run in parallel. Mean mission time over four cases: 46 s with the
best-route allocator, 60 s with a fixed assignment.

## Decentralised auction

`python -m fleet.auction --loss 0 0.5 0.9`

Robots claim jobs over a simulated lossy network. All four cases complete at each
loss rate, at a mean of about 48 s against 47 s centrally. Collision avoidance and
station turns still use shared state. With two robots and two boxes, claims rarely
conflict, so this is a light test of message loss.

## Distributed fleet over ROS 2

Run each in its own terminal, with ROS sourced:
`python -m fleet.ros2_fleet_bridge --view`, `python -m fleet.ros2_agent r1`,
`python -m fleet.ros2_agent r2`, then
`python -m fleet.ros2_mission "bring the red box to station b then bring the blue box to station a"`.

`--loss 0.5` on an agent drops half of the messages it receives from its peer.

## Distributed fleet over ROS 2

Run each in its own terminal, with ROS sourced:
`python -m fleet.ros2_fleet_bridge --view`, `python -m fleet.ros2_agent r1`,
`python -m fleet.ros2_agent r2`, then
`python -m fleet.ros2_mission "bring the red box to station b then bring the blue box to station a"`.

`--loss 0.5` on an agent drops half of the messages it receives from its peer.

## Distributed fleet over ROS 2

Run each in its own terminal, with ROS sourced:
`python -m fleet.ros2_fleet_bridge --view`, `python -m fleet.ros2_agent r1`,
`python -m fleet.ros2_agent r2`, then
`python -m fleet.ros2_mission "bring the red box to station b then bring the blue box to station a"`.

`--loss 0.5` on an agent drops half of the messages it receives from its peer.

## License
Apache-2.0