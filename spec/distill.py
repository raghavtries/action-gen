# teacher labels perturbed states dagger and student training
import argparse
from collections import deque
from pathlib import Path

import numpy as np
import torch

from .env import PushEnv
from .nets import ACT, device, prop_vec
from .student import S_HIST, S_HORIZON, Student
from .teacher import HIST, MAX_PREFIX, Teacher, load_demos

LABEL_STEPS = 20


def hist_idx(t, n, T):
    return np.clip(np.arange(t - n + 1, t + 1), 0, T - 1)


@torch.no_grad()
def query(teacher, imgs, props, goals, dev, bs=64):
    out = []
    for i in range(0, len(imgs), bs):
        f = lambda x: torch.as_tensor(np.stack(x[i:i + bs])).to(dev)
        out.append(teacher.sample(f(imgs), f(props), f(goals), steps=LABEL_STEPS).cpu().numpy())
    return np.concatenate(out)


def consequences(env, state, plan_abs):
    env.set_state(state)
    c0 = env.cube_xy()
    start = c0.copy()
    contact = []
    for a in plan_abs:
        env.step(a, img=False)
        contact.append(env.contact())
    return np.array([*(env.cube_xy() - c0), np.mean(contact), env.progress(start)], np.float32)


def sample_row(img, prop_hist, goal, q, ref_abs, target_abs, w, state, rng, ref_drop=0.2):
    ref = ref_abs - q if rng.random() > ref_drop else np.zeros((S_HORIZON, ACT))
    return dict(img=img, prop=prop_hist, goal=goal, ref=ref.astype(np.float32),
                target=(target_abs - q).astype(np.float32), w=np.float32(w), state=state)


def save(rows, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **{k: np.stack([r[k] for r in rows]) for k in rows[0]})


def label(demos, ckpt, out, stride=2, perturb_every=10, seed=0):
    dev = device()
    teacher = Teacher.load(ckpt, dev)
    env = PushEnv()
    rng = np.random.default_rng(seed)
    rows, cons = [], []
    for k, ep in enumerate(load_demos(demos)):
        T = len(ep["q"])
        H = [hist_idx(t, HIST, T) for t in range(T)]
        plans = query(teacher, [ep["img"][h] for h in H], [ep["prop"][h] for h in H], [ep["goal"][t] for t in range(T)], dev)
        plan_abs = plans + ep["q"][:, None]
        for t in range(0, T, stride):
            o = rng.integers(0, MAX_PREFIX)
            src = max(t - o, 0)
            ref = plan_abs[src][t - src:t - src + S_HORIZON]
            if len(ref) < S_HORIZON:
                ref = np.concatenate([ref, ref[-1:].repeat(S_HORIZON - len(ref), 0)])
            w = 3.0 if ep["contact"][t] else 1.0
            rows.append(sample_row(ep["img"][t], ep["prop"][hist_idx(t, S_HIST, T)], ep["goal"][t], ep["q"][t], ref,
                                   plan_abs[t][:S_HORIZON], w, ep["state"][t], rng))
            if t % perturb_every == 0:
                rows.append(perturbed(env, teacher, ep, t, plan_abs[t], rng, dev))
                cons.append(np.concatenate([[k, t], consequences(env, ep["state"][t], plan_abs[t])]))
        print(f"label ep {k} rows {len(rows)}", flush=True)
    save(rows, out)
    np.save(str(out).replace(".npz", "_cons.npy"), np.array(cons))


def perturbed(env, teacher, ep, t, plan_abs, rng, dev):
    env.set_state(ep["state"][t])
    if rng.random() < 0.5:
        env.push_cube(rng.normal(0, 1.5, 2))
    else:
        env.target = env.target + rng.normal(0, 0.08, ACT)
    imgs, props = deque(maxlen=HIST), deque(maxlen=S_HIST)
    for _ in range(S_HIST):
        o = env.step(env.target)
        imgs.append(o["img"])
        props.append(prop_vec(o))
    state = env.get_state()
    pr = np.stack(props)
    new = query(teacher, [np.stack(imgs)], [pr[-HIST:]], [o["goal"]], dev)[0] + o["q"]
    return sample_row(o["img"], pr, o["goal"].astype(np.float32), o["q"], plan_abs[S_HIST:S_HIST * 2], new[:S_HORIZON],
                      3.0, state, rng, ref_drop=0.0)


def load_rows(root):
    files = sorted(Path(root).glob("*.npz"))
    z = [np.load(f) for f in files]
    return {k: np.concatenate([d[k] for d in z]) for k in z[0].files}


def train(root, out, epochs=40, bs=256, lr=1e-3, seed=0, prop_stats=None):
    dev = device()
    torch.manual_seed(seed)
    D = load_rows(root)
    m = Student().to(dev)
    P = D["prop"].reshape(-1, D["prop"].shape[-1])
    m.p_mean.copy_(torch.as_tensor(P.mean(0)))
    m.p_std.copy_(torch.as_tensor(P.std(0) + 1e-3))
    opt = torch.optim.AdamW(m.parameters(), lr=lr)
    p = D["w"] / D["w"].sum()
    n = len(p)
    rng = np.random.default_rng(seed)
    for ep in range(epochs):
        tot = 0.0
        for _ in range(max(n // bs, 1)):
            i = rng.choice(n, bs, p=p)
            f = lambda k: torch.as_tensor(D[k][i]).to(dev)
            pred, _ = m(f("img"), f("prop"), f("goal"), f("ref"))
            loss = ((pred - f("target")) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item()
        print(f"student epoch {ep} loss {tot / max(n // bs, 1):.5f}", flush=True)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    m.save(out)


@torch.no_grad()
def dagger(teacher_ck, student_ck, out, episodes=20, max_steps=300, every=8, seed=100):
    dev = device()
    teacher, student = Teacher.load(teacher_ck, dev), Student.load(student_ck, dev)
    env = PushEnv()
    rng = np.random.default_rng(seed)
    rows = []
    for e in range(episodes):
        o = env.reset(seed + e)
        imgs, props = deque([o["img"]] * HIST, maxlen=HIST), deque([prop_vec(o)] * S_HIST, maxlen=S_HIST)
        plan, k = None, 0
        for t in range(max_steps):
            if plan is None or k >= every:
                d = query(teacher, [np.stack(imgs)], [np.stack(props)[-HIST:]], [o["goal"]], dev)[0]
                plan, k = d + o["q"], 0
            ref = plan[k:k + S_HORIZON]
            ref = np.concatenate([ref, ref[-1:].repeat(S_HORIZON - len(ref), 0)]) if len(ref) < S_HORIZON else ref
            f = lambda x: torch.as_tensor(np.asarray(x, np.float32))[None].to(dev)
            a, _ = student(torch.as_tensor(o["img"])[None].to(dev), f(np.stack(props)), f(o["goal"]), f(ref - o["q"]))
            a = a[0].cpu().numpy() + o["q"]
            dev_q = np.abs(o["q"] - plan[k]).max()
            if t % 2 == 0:
                new = query(teacher, [np.stack(imgs)], [np.stack(props)[-HIST:]], [o["goal"]], dev)[0] + o["q"]
                w = 3.0 if o["contact"] or dev_q > 0.05 else 1.0
                rows.append(sample_row(o["img"], np.stack(props), o["goal"].astype(np.float32), o["q"], ref,
                                       new[:S_HORIZON], w, env.get_state(), rng, ref_drop=0.0))
            o = env.step(a[0])
            imgs.append(o["img"])
            props.append(prop_vec(o))
            k += 1
            if env.success():
                break
        print(f"dagger ep {e} steps {t + 1} ok {env.success()} rows {len(rows)}", flush=True)
    save(rows, out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["label", "train", "dagger"])
    ap.add_argument("--demos", default="data/demos")
    ap.add_argument("--teacher", default="data/ckpt/teacher.pt")
    ap.add_argument("--student", default="data/ckpt/student.pt")
    ap.add_argument("--rows", default="data/distill")
    ap.add_argument("--round", type=int, default=0)
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--epochs", type=int, default=40)
    a = ap.parse_args()
    if a.cmd == "label":
        label(a.demos, a.teacher, Path(a.rows) / "teacher.npz")
    elif a.cmd == "train":
        train(a.rows, a.student, a.epochs)
    else:
        dagger(a.teacher, a.student, Path(a.rows) / f"dagger_{a.round}.npz", a.episodes)


if __name__ == "__main__":
    main()
