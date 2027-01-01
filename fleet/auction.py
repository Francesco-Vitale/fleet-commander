"""Decentralised task allocation over an unreliable network.

Each robot repeatedly broadcasts only its own claim and the jobs it knows are
done. Repetition copes with lost messages; silence releases a robot's claim.

python -m fleet.auction --loss 0 0.5 0.9
"""
import argparse
import math
import random

from . import world
from .messages import VelocityCommand
from .multi import REACH, TICK, Coordinator, Fleet, _length, jobs_from
from .planner import RulePlanner

SEND_EVERY = 4       # ticks: 5 Hz
SETTLE = 1.0         # s to hear competing claims before moving
SILENCE = 3.0        # s without a message before a claim expires


class Agent:
    def __init__(self, name):
        self.name, self.claim, self.done = name, None, set()   # claim: (job, cost)
        self.peers = {}                                        # name -> (time, claim)

    def message(self):
        return self.name, self.claim, frozenset(self.done)

    def receive(self, msg, now):
        name, claim, done = msg
        self.peers[name] = (now, claim)
        self.done |= done

    def beaten(self, job, cost, now) -> bool:
        """Does a live peer hold a better claim on this job?"""
        return any(c and c[0] == job and (c[1], name) < (cost, self.name)
                   for name, (t, c) in self.peers.items() if now - t < SILENCE)


class AuctionCoordinator(Coordinator):
    def __init__(self, fleet, jobs, loss=0.0, seed=0, fail=None, log=print):
        super().__init__(fleet, log)
        self.jobs, self.loss, self.fail = jobs, loss, fail     # fail: (name, time)
        self.rng = random.Random(seed)
        self.agents = {r.name: Agent(r.name) for r in fleet.robots}
        self.dead, self.ticks = set(), 0

    def _network(self):
        self.ticks += 1
        now = self.fleet.data.time
        if self.ticks % SEND_EVERY:
            return
        for sender, agent in self.agents.items():
            for name, other in self.agents.items():
                if (name != sender and sender not in self.dead
                        and self.rng.random() >= self.loss):
                    other.receive(agent.message(), now)

    def _cost(self, me, job):
        box = self.fleet.object_xy(job[0].target)
        return _length(me.xy, box) + _length(box, world.STATIONS[job[2].target])

    def _delivered(self, job):
        return math.dist(self.fleet.object_xy(job[0].target),
                         world.STATIONS[job[2].target]) < .3

    def _taken(self, me, box):
        return any(o.carrying == box for o in self._others(me))

    def agent_worker(self, me):
        agent = self.agents[me.name]
        while len(agent.done) < len(self.jobs):
            now = self.fleet.data.time
            options = []
            for i, job in enumerate(self.jobs):
                if i not in agent.done and not self._taken(me, job[0].target):
                    cost = self._cost(me, job)
                    if not agent.beaten(i, cost, now):
                        options.append((cost, i))
            if not options:
                if math.dist(me.xy, me.home) > 0.5:      # do not block a station
                    yield from self.goto(me, "home", me.home)
                me.send_velocity(VelocityCommand())
                yield
                continue
            cost, i = min(options)
            agent.claim = (i, cost)
            me.send_velocity(VelocityCommand())
            for _ in range(round(SETTLE / TICK)):
                yield
            job, box = self.jobs[i], self.jobs[i][0].target
            lost = lambda: (i in agent.done or self._taken(me, box)
                            or agent.beaten(i, cost, self.fleet.data.time))
            if self._delivered(job):             # sensed: someone else did it
                agent.done.add(i)
            elif not lost():
                self.log(f"[{me.name}] takes {box}")
                for _ in self.goto(me, box, self.fleet.object_xy(box)):
                    if lost():
                        break
                    yield
                if not lost() and math.dist(me.xy, self.fleet.object_xy(box)) <= REACH:
                    me.carrying = box
                    yield from self.worker_steps(me, job[2:])
                    agent.done.add(i)
            agent.claim = None
        yield from self.goto(me, "home", me.home)

    def run(self, on_tick=lambda: None, limit=240.0):
        active = {r: self.agent_worker(r) for r in self.fleet.robots}
        while active and self.fleet.data.time < limit:
            for robot, gen in list(active.items()):
                if self.fail and robot.name == self.fail[0] and self.fleet.data.time >= self.fail[1]:
                    self.dead.add(robot.name)
                    robot.send_velocity(VelocityCommand())
                    del active[robot]
                elif next(gen, "done") == "done":
                    del active[robot]
            self._network()
            self.fleet.step()
            on_tick()
        return all(self._delivered(j) for j in self.jobs)


def make_jobs(red, blue):
    text = f"bring the red box to station {red} then bring the blue box to station {blue}"
    return jobs_from(RulePlanner().plan(text, set(world.BOXES) | set(world.STATIONS)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--loss", type=float, nargs="+", default=[0.0, 0.5, 0.9])
    for loss in ap.parse_args().loss:
        times, ok = [], 0
        for red, blue in ["aa", "ab", "ba", "bb"]:
            fleet = Fleet()
            try:
                done = AuctionCoordinator(fleet, make_jobs(red, blue), loss,
                                          log=lambda *_: None).run()
            except RuntimeError as e:
                print(f"  {red}{blue}: {e}")
                done = False
            ok += done
            times.append(fleet.data.time)
            print(f"  loss {loss:.0%} red->{red} blue->{blue}: "
                  f"{'ok' if done else 'FAILED'} {fleet.data.time:.1f} s", flush=True)
        print(f"loss {loss:.0%}: {ok}/4 completed, mean {sum(times) / 4:.1f} s")


if __name__ == "__main__":
    main()
