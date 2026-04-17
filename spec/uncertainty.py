# disagreement and task aware failure estimators with calibration
import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from .distill import load_rows
from .env import PushEnv
from .nets import ACT, PROP, device
from .student import S_HORIZON, Student

HOLD = 4


class UncNet(nn.Module):
    def __init__(self, hid=128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(128 + PROP + S_HORIZON * ACT, hid), nn.Mish(), nn.Linear(hid, hid), nn.Mish(),
                                 nn.Linear(hid, 2))

    def forward(self, feat, prop, act):
        o = self.net(torch.cat([feat, prop, act.flatten(1)], -1))
        return o[:, 0], o[:, 1]


def branch(env, state, plan_abs):
    env.set_state(state)
    start, contact = env.cube_xy(), []
    for a in [*plan_abs, *[plan_abs[-1]] * HOLD]:
        env.step(a, img=False)
        contact.append(env.contact())
    return env.progress(start), np.array(contact), env.cube_xy()


@torch.no_grad()
def build(rows_dir, student_ck, out, n=4000, seed=0):
    dev = device()
    st = Student.load(student_ck, dev)
    D = load_rows(rows_dir)
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(D["w"]), min(n, len(D["w"])), replace=False)
    env = PushEnv()
    rec = dict(feat=[], prop=[], act=[], disagree=[], fail=[])
    for j, i in enumerate(idx):
        f = lambda k: torch.as_tensor(D[k][i:i + 1]).to(dev)
        a, h = st(f("img"), f("prop"), f("goal"), f("ref"))
        a = a[0].cpu().numpy()
        q = D["prop"][i, -1, :ACT]
        ps, cs, xs = branch(env, D["state"][i], a + q)
        pt, ct, xt = branch(env, D["state"][i], D["target"][i] + q)
        lost = ct.mean() > 0.5 and cs.mean() < 0.2
        fail = (pt - ps > 0.05) or lost or np.linalg.norm(xs - xt) > 0.02
        rec["feat"].append(h[0].cpu().numpy())
        rec["prop"].append(D["prop"][i, -1])
        rec["act"].append(a)
        rec["disagree"].append(np.linalg.norm(a - D["target"][i], axis=1).mean())
        rec["fail"].append(float(fail))
        if j % 200 == 0:
            print(f"branch {j}/{len(idx)} fail rate {np.mean(rec['fail']):.3f}", flush=True)
    np.savez(out, **{k: np.asarray(v, np.float32) for k, v in rec.items()})


def calibration(p, y, bins=10):
    edges = np.linspace(0, 1, bins + 1)
    rows, ece = [], 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p >= lo) & (p < hi)
        if m.any():
            rows.append(dict(lo=lo, hi=hi, n=int(m.sum()), pred=float(p[m].mean()), freq=float(y[m].mean())))
            ece += m.mean() * abs(p[m].mean() - y[m].mean())
    return rows, float(ece)


def fit(data, out, epochs=200, lr=1e-3, seed=0):
    torch.manual_seed(seed)
    z = {k: torch.as_tensor(v) for k, v in np.load(data).items()}
    n = len(z["fail"])
    perm = torch.randperm(n)
    tr, va = perm[: int(0.8 * n)], perm[int(0.8 * n):]
    m = UncNet()
    opt = torch.optim.Adam(m.parameters(), lr=lr, weight_decay=1e-5)
    pm, ps = z["prop"][tr].mean(0), z["prop"][tr].std(0) + 1e-3
    for ep in range(epochs):
        d, f = m(z["feat"][tr], (z["prop"][tr] - pm) / ps, z["act"][tr])
        loss = F.mse_loss(d, torch.log(z["disagree"][tr] + 1e-4)) + F.binary_cross_entropy_with_logits(f, z["fail"][tr])
        opt.zero_grad()
        loss.backward()
        opt.step()
    with torch.no_grad():
        d, f = m(z["feat"][va], (z["prop"][va] - pm) / ps, z["act"][va])
        p_task = torch.sigmoid(f).numpy()
        y = z["fail"][va].numpy()
        dis = d.numpy()
    rows, ece = calibration(p_task, y)
    auc_task = auc(p_task, y)
    auc_dis = auc(dis, y)
    print(f"val fail rate {y.mean():.3f}  auc task {auc_task:.3f}  auc disagree {auc_dis:.3f}  ece {ece:.3f}")
    for r in rows:
        print(f"  [{r['lo']:.1f},{r['hi']:.1f}) n {r['n']:>4}  pred {r['pred']:.3f}  freq {r['freq']:.3f}")
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(state=m.state_dict(), pm=pm, ps=ps), out)


def auc(s, y):
    r = s.argsort().argsort() + 1
    npos, nneg = y.sum(), len(y) - y.sum()
    return float((r[y > 0.5].sum() - npos * (npos + 1) / 2) / max(npos * nneg, 1))


class Estimator:
    def __init__(self, path, dev="cpu"):
        ck = torch.load(path, map_location=dev)
        self.m = UncNet().to(dev).eval()
        self.m.load_state_dict(ck["state"])
        self.pm, self.ps = ck["pm"].to(dev), ck["ps"].to(dev)

    @torch.no_grad()
    def __call__(self, feat, prop, act):
        d, f = self.m(feat, (prop - self.pm) / self.ps, act)
        return float(torch.sigmoid(f)[0]), float(d.exp()[0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "fit"])
    ap.add_argument("--rows", default="data/distill")
    ap.add_argument("--student", default="data/ckpt/student.pt")
    ap.add_argument("--data", default="data/unc.npz")
    ap.add_argument("--out", default="data/ckpt/unc.pt")
    ap.add_argument("--n", type=int, default=4000)
    a = ap.parse_args()
    if a.cmd == "build":
        build(a.rows, a.student, a.data, a.n)
    else:
        fit(a.data, a.out)


if __name__ == "__main__":
    main()
