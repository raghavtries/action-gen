# scripted push expert either side with deliberate misses then recovery
import numpy as np

from .env import Z_PUSH

HALF, R, Z_HIGH = 0.03, 0.02, 0.32


class Expert:
    def __init__(self, max_step=0.03, p_miss=0.2, seed=0):
        self.max_step, self.p_miss = max_step, p_miss
        self.rng = np.random.default_rng(seed)
        self.reset()

    def reset(self):
        self.phase = "approach"
        self.side = self.rng.choice([-1, 1])
        self.miss = self.rng.random() < self.p_miss

    def ik(self, env, target):
        e = target - env.tip_pos()
        n = np.linalg.norm(e)
        if n > self.max_step:
            e *= self.max_step / n
        J = env.jac()
        return env.q() + J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(3), e)

    def act(self, env):
        if env.success():
            self.phase = "hold"
            return env.q()
        c, g = env.cube_xy(), env.goal
        d = (g - c) / (np.linalg.norm(g - c) + 1e-9)
        perp = np.array([-d[1], d[0]])
        side = c + perp * self.side * 0.1 - d * 0.03
        off = perp * (0.045 if self.miss else 0)
        behind = c - d * (HALF + R + 0.03) + off
        tip = env.tip_pos()
        lat = np.cross(np.append(d, 0), np.append(tip[:2] - c, 0))[2]
        if self.phase == "approach":
            target = np.array([*side, Z_HIGH])
            if np.linalg.norm(tip[:2] - side) < 0.02:
                self.phase = "down"
        elif self.phase == "down":
            target = np.array([*side, Z_PUSH])
            if abs(tip[2] - Z_PUSH) < 0.012:
                self.phase = "behind"
        elif self.phase == "behind":
            target = np.array([*behind, Z_PUSH])
            if np.linalg.norm(tip[:2] - behind) < 0.015:
                self.phase = "push"
        elif self.phase == "push":
            target = np.array([*(c + d * 0.03 + off), Z_PUSH])
            if abs(lat) > 0.02 or np.dot(tip[:2] - c, d) > 0:
                self.phase, self.miss = "retreat", False
        else:
            target = np.array([*tip[:2], Z_HIGH])
            if tip[2] > Z_HIGH - 0.02:
                self.phase = "approach"
        return self.ik(env, target)
