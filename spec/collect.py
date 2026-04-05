# record expert demos with images and sim states
import argparse
from pathlib import Path

import numpy as np

from .env import PushEnv
from .expert import Expert

KEYS = ["img", "q", "dq", "contact", "goal", "cube", "action", "state"]


def episode(env, ex, seed, max_steps=300):
    env.reset(seed)
    ex.reset()
    out = {k: [] for k in KEYS}
    o = env.obs()
    for _ in range(max_steps):
        a = ex.act(env)
        for k in KEYS[:-2]:
            out[k].append(o[k])
        out["action"].append(a)
        out["state"].append(env.get_state())
        o = env.step(a)
        if env.success() and ex.phase == "hold":
            break
    ep = {k: np.asarray(v) for k, v in out.items()}
    ep["success"] = np.array(env.success())
    return ep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/demos")
    ap.add_argument("--episodes", type=int, default=300)
    ap.add_argument("--p_miss", type=float, default=0.2)
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    env, ex = PushEnv(), Expert(p_miss=a.p_miss)
    for i in range(a.episodes):
        ep = episode(env, ex, i)
        if ep["success"]:
            np.savez_compressed(out / f"ep_{i:05d}.npz", **ep)
        print(f"ep {i} steps {len(ep['q'])} ok {bool(ep['success'])}", flush=True)


if __name__ == "__main__":
    main()
