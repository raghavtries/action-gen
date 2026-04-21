# future state at plan delivery dynamics baseline plus learned residual
import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .env import POLICY_HZ
from .nets import ACT
from .teacher import load_demos

F_HIST, LEAD = 4, 3
SD = 2 * ACT + 1 + 2
OUT = ACT + 2


def baseline(hist, sched):
    q, cube = hist[-1, :ACT], hist[-1, -2:]
    v = (hist[-1, -2:] - hist[-2, -2:])
    q_hat = q + 0.8 * (sched[-1] - q)
    return np.concatenate([q_hat, cube + v * len(sched)])


class Residual(nn.Module):
    def __init__(self, hid=128):
        super().__init__()
        self.net = nn.Sequential(nn.Conv1d(SD, 32, 3, padding=1), nn.Mish(), nn.Flatten(),
                                 nn.Linear(32 * F_HIST, hid), nn.Mish())
        self.head = nn.Sequential(nn.Linear(hid + LEAD * ACT, hid), nn.Mish(), nn.Linear(hid, 2 * OUT))

    def forward(self, hist, sched):
        h = self.net(hist.transpose(1, 2))
        mu, logvar = self.head(torch.cat([h, sched.flatten(1)], -1)).chunk(2, -1)
        return mu, logvar.clamp(-10, 4)


def dataset(demos):
    X, S, B, Y = [], [], [], []
    for ep in load_demos(demos):
        st = np.concatenate([ep["q"], ep["dq"], ep["contact"][:, None], ep["cube"]], 1).astype(np.float32)
        T = len(st)
        for t in range(F_HIST, T - LEAD):
            h, s = st[t - F_HIST + 1:t + 1], ep["action"][t:t + LEAD].astype(np.float32)
            b = baseline(h, s)
            X.append(h)
            S.append(s - h[-1, :ACT])
            B.append(b)
            Y.append(np.concatenate([st[t + LEAD, :ACT], st[t + LEAD, -2:]]) - b)
    return [torch.as_tensor(np.stack(v), dtype=torch.float32) for v in (X, S, B, Y)]


def fit(demos, out, epochs=60, bs=512, lr=1e-3):
    X, S, B, Y = dataset(demos)
    xm, xs = X.flatten(0, 1).mean(0), X.flatten(0, 1).std(0) + 1e-3
    ys = Y.std(0) + 1e-4
    n = len(X)
    perm = torch.randperm(n)
    tr, va = perm[: int(0.9 * n)], perm[int(0.9 * n):]
    m = Residual()
    opt = torch.optim.Adam(m.parameters(), lr=lr)
    for ep in range(epochs):
        for i in range(0, len(tr), bs):
            b = tr[i:i + bs]
            mu, lv = m((X[b] - xm) / xs, S[b])
            loss = (0.5 * (lv + (Y[b] / ys - mu) ** 2 / lv.exp())).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    with torch.no_grad():
        mu, lv = m((X[va] - xm) / xs, S[va])
        base_err = Y[va].norm(dim=-1).mean()
        res_err = (Y[va] - mu * ys).norm(dim=-1).mean()
        cover = ((Y[va] / ys - mu).abs() < 2 * (0.5 * lv).exp()).float().mean()
    print(f"lead {LEAD / POLICY_HZ:.2f}s  baseline err {base_err:.4f}  residual err {res_err:.4f}  2sigma cover {cover:.3f}")
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(dict(state=m.state_dict(), xm=xm, xs=xs, ys=ys), out)


class Forecaster:
    def __init__(self, path=None):
        self.m = None
        if path and Path(path).exists():
            ck = torch.load(path)
            self.m = Residual().eval()
            self.m.load_state_dict(ck["state"])
            self.xm, self.xs, self.ys = ck["xm"], ck["xs"], ck["ys"]

    @torch.no_grad()
    def __call__(self, hist, sched):
        sched = np.asarray(sched[:LEAD], np.float32)
        if len(sched) < LEAD:
            sched = np.concatenate([sched, sched[-1:].repeat(LEAD - len(sched), 0)])
        b = baseline(hist, sched)
        if self.m is None:
            return b, np.zeros(OUT)
        h = (torch.as_tensor(hist, dtype=torch.float32)[None] - self.xm) / self.xs
        mu, lv = self.m(h, torch.as_tensor(sched - hist[-1, :ACT])[None])
        return b + (mu[0] * self.ys).numpy(), ((0.5 * lv[0]).exp() * self.ys).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--demos", default="data/demos")
    ap.add_argument("--out", default="data/ckpt/forecast.pt")
    a = ap.parse_args()
    fit(a.demos, a.out)


if __name__ == "__main__":
    main()
