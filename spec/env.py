# torque push env with pd tracking camera and state snapshots
from pathlib import Path

import mujoco
import numpy as np

MODEL = Path(__file__).resolve().parents[1] / "models" / "push.xml"
POLICY_HZ, CTRL_HZ = 20, 100
TICKS = CTRL_HZ // POLICY_HZ
Z_PUSH = 0.23
SUCCESS_TOL = 0.03
RES = 96
KP = np.array([80.0, 150.0, 100.0, 40.0])
KD = np.array([4.0, 6.0, 5.0, 2.0])
JOINTS = ["yaw", "shoulder", "elbow", "wrist"]
FULL = mujoco.mjtState.mjSTATE_FULLPHYSICS


class PushEnv:
    def __init__(self, res=RES, seed=0):
        self.m = mujoco.MjModel.from_xml_path(str(MODEL))
        self.d = mujoco.MjData(self.m)
        self.tip = self.m.site("tip").id
        self.goal_site = self.m.site("goal").id
        self.cube_q = self.m.joint("cube").qposadr[0]
        self.cube_body = self.m.body("cube").id
        self.pusher, self.cube_geom = self.m.geom("pusher").id, self.m.geom("cube_geom").id
        self.qadr = np.array([self.m.joint(n).qposadr[0] for n in JOINTS])
        self.vadr = np.array([self.m.joint(n).dofadr[0] for n in JOINTS])
        self.lo, self.hi = np.array([self.m.joint(n).range for n in JOINTS]).T
        self.sub = int(round(1 / CTRL_HZ / self.m.opt.timestep))
        self.renderer = mujoco.Renderer(self.m, res, res)
        self.rng = np.random.default_rng(seed)
        self.target = np.zeros(4)

    def reset(self, seed=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        mujoco.mj_resetData(self.m, self.d)
        self.d.qpos[self.qadr] = np.array([0, 0.6, 1.6, 0.9]) + self.rng.normal(0, 0.1, 4)
        while True:
            cube = self.rng.uniform([0.38, -0.2], [0.6, 0.2])
            goal = self.rng.uniform([0.35, -0.25], [0.68, 0.25])
            if 0.1 < np.linalg.norm(goal - cube) < 0.25:
                break
        yaw = self.rng.uniform(-np.pi, np.pi)
        self.d.qpos[self.cube_q:self.cube_q + 7] = [*cube, Z_PUSH, np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        self.m.geom_friction[self.cube_geom][0] = self.rng.uniform(0.3, 1.0)
        self.goal = goal
        self.m.site_pos[self.goal_site][:2] = goal
        self.target = self.q()
        mujoco.mj_forward(self.m, self.d)
        return self.obs()

    @property
    def t(self):
        return self.d.time

    def q(self):
        return self.d.qpos[self.qadr].copy()

    def dq(self):
        return self.d.qvel[self.vadr].copy()

    def tip_pos(self):
        return self.d.site_xpos[self.tip].copy()

    def cube_xy(self):
        return self.d.qpos[self.cube_q:self.cube_q + 2].copy()

    def contact(self):
        return float(any({c.geom1, c.geom2} == {self.pusher, self.cube_geom} for c in self.d.contact[:self.d.ncon]))

    def render(self):
        self.renderer.update_scene(self.d, camera="cam")
        return self.renderer.render().copy()

    def obs(self, img=True):
        o = dict(t=self.t, q=self.q(), dq=self.dq(), contact=self.contact(), goal=self.goal.copy(), cube=self.cube_xy())
        if img:
            o["img"] = self.render()
        return o

    def torque(self, tau):
        self.d.ctrl[:] = tau
        for _ in range(self.sub):
            mujoco.mj_step(self.m, self.d)

    def pd(self, target):
        return KP * (np.clip(target, self.lo, self.hi) - self.q()) - KD * self.dq()

    def step(self, target, img=True):
        prev, self.target = self.target, np.asarray(target, float)
        for i in range(TICKS):
            self.torque(self.pd(prev + (self.target - prev) * (i + 1) / TICKS))
        return self.obs(img)

    def push_cube(self, force, dur=0.1):
        self.d.xfrc_applied[self.cube_body, :2] = force
        for _ in range(int(dur * CTRL_HZ)):
            self.torque(self.pd(self.target))
        self.d.xfrc_applied[self.cube_body] = 0

    def get_state(self):
        s = np.zeros(mujoco.mj_stateSize(self.m, FULL))
        mujoco.mj_getState(self.m, self.d, s, FULL)
        return np.concatenate([s, self.goal, self.target, [self.m.geom_friction[self.cube_geom][0]]])

    def set_state(self, s):
        n = mujoco.mj_stateSize(self.m, FULL)
        mujoco.mj_setState(self.m, self.d, s[:n], FULL)
        self.goal, self.target = s[n:n + 2].copy(), s[n + 2:n + 6].copy()
        self.m.geom_friction[self.cube_geom][0] = s[n + 6]
        self.m.site_pos[self.goal_site][:2] = self.goal
        mujoco.mj_forward(self.m, self.d)

    def cube_err(self):
        return float(np.linalg.norm(self.cube_xy() - self.goal))

    def progress(self, start_xy):
        d0 = np.linalg.norm(start_xy - self.goal)
        return float(1 - self.cube_err() / max(d0, 1e-6))

    def success(self):
        return self.cube_err() < SUCCESS_TOL

    def jac(self):
        J = np.zeros((3, self.m.nv))
        mujoco.mj_jacSite(self.m, self.d, J, None, self.tip)
        return J[:, self.vadr]
