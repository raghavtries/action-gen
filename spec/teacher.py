# diffusion teacher with committed prefix inpainting
import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

from .nets import ACT, PROP, Cnn, Unet1D, cosine_ab, device

HIST, HORIZON, MAX_PREFIX = 2, 16, 8


class Teacher(nn.Module):
    def __init__(self, K=100, ddim=10, cond=256):
        super().__init__()
        self.K, self.ddim = K, ddim
        self.cnn = Cnn(32, 128)
        self.cond = nn.Sequential(nn.Linear(HIST * (128 + PROP) + 2, cond), nn.Mish(), nn.Linear(cond, cond))
        self.net = Unet1D(2 * ACT + 1, ACT, cond)
        self.register_buffer("ab", cosine_ab(K))
        for k, n in [("p_mean", PROP), ("p_std", PROP), ("a_mean", ACT), ("a_std", ACT)]:
            self.register_buffer(k, torch.zeros(n) if "mean" in k else torch.ones(n))

    def encode(self, img, prop, goal):
        B = len(img)
        f = self.cnn(img.flatten(0, 1)).view(B, HIST, -1)
        x = torch.cat([f, (prop - self.p_mean) / self.p_std], -1).flatten(1)
        return self.cond(torch.cat([x, goal], -1))

    def inputs(self, y, known, mask):
        return torch.cat([y * (1 - mask) + known * mask, known * mask, mask], -1)

    def loss(self, img, prop, goal, act):
        y0 = (act - self.a_mean) / self.a_std
        B = len(y0)
        p = torch.randint(0, MAX_PREFIX + 1, (B,), device=y0.device)
        p = torch.where(torch.rand(B, device=y0.device) < 0.3, torch.zeros_like(p), p)
        mask = (torch.arange(HORIZON, device=y0.device)[None] < p[:, None]).float()[..., None]
        t = torch.randint(0, self.K, (B,), device=y0.device)
        eps = torch.randn_like(y0)
        ab = self.ab[t][:, None, None]
        yt = ab.sqrt() * y0 + (1 - ab).sqrt() * eps
        pred = self.net(self.inputs(yt, y0, mask), t, self.encode(img, prop, goal))
        w = 1 - mask
        return ((pred - eps) ** 2 * w).sum() / (w.sum() * ACT).clamp(min=1)

    @torch.no_grad()
    def sample(self, img, prop, goal, prefix=None, steps=None, noise=None):
        c = self.encode(img, prop, goal)
        B = len(c)
        y = noise if noise is not None else torch.randn(B, HORIZON, ACT, device=c.device)
        known = torch.zeros_like(y)
        mask = torch.zeros(B, HORIZON, 1, device=c.device)
        if prefix is not None and prefix.shape[1]:
            n = min(prefix.shape[1], MAX_PREFIX)
            known[:, :n] = (prefix[:, :n] - self.a_mean) / self.a_std
            mask[:, :n] = 1
        ts = np.linspace(self.K - 1, 0, steps or self.ddim).round().astype(int)
        for i, t in enumerate(ts):
            ab = self.ab[t]
            y = mask * (ab.sqrt() * known + (1 - ab).sqrt() * torch.randn_like(y)) + (1 - mask) * y
            eps = self.net(self.inputs(y, known, mask), torch.full((B,), int(t), device=c.device), c)
            y0 = ((y - (1 - ab).sqrt() * eps) / ab.sqrt()).clamp(-6, 6)
            prev = self.ab[ts[i + 1]] if i + 1 < len(ts) else torch.ones((), device=c.device)
            y = prev.sqrt() * y0 + (1 - prev).sqrt() * eps
        y = mask * known + (1 - mask) * y
        return y * self.a_std + self.a_mean

    def save(self, path):
        torch.save(dict(state=self.state_dict(), K=self.K, ddim=self.ddim), path)

    @classmethod
    def load(cls, path, dev="cpu"):
        ck = torch.load(path, map_location=dev)
        m = cls(ck["K"], ck["ddim"])
        m.load_state_dict(ck["state"])
        return m.to(dev).eval()


def load_demos(root):
    eps = []
    for f in sorted(Path(root).glob("ep_*.npz")):
        z = dict(np.load(f))
        z["prop"] = np.concatenate([z["q"], z["dq"], z["contact"][:, None]], 1).astype(np.float32)
        eps.append(z)
    return eps


def window(ep, t):
    T = len(ep["q"])
    h = np.clip(np.arange(t - HIST + 1, t + 1), 0, T - 1)
    f = np.clip(np.arange(t, t + HORIZON), 0, T - 1)
    return ep["img"][h], ep["prop"][h], ep["goal"][t].astype(np.float32), (ep["action"][f] - ep["q"][t]).astype(np.float32)


def batch(items, dev):
    cols = list(zip(*items))
    return [torch.as_tensor(np.stack(c)).to(dev) for c in cols]


def train(demos, out, epochs=100, bs=64, lr=3e-4, ema=0.995, seed=0):
    dev = device()
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    eps = load_demos(demos)
    m = Teacher().to(dev)
    P = np.concatenate([e["prop"] for e in eps])
    A = np.concatenate([np.stack([window(e, t)[3] for t in range(len(e["q"]))]).reshape(-1, ACT) for e in eps])
    for k, v in zip(["p_mean", "p_std", "a_mean", "a_std"], [P.mean(0), P.std(0) + 1e-3, A.mean(0), A.std(0) + 1e-3]):
        getattr(m, k).copy_(torch.as_tensor(v))
    avg = Teacher().to(dev)
    avg.load_state_dict(m.state_dict())
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=1e-6)
    idx = [(i, t) for i, e in enumerate(eps) for t in range(len(e["q"]))]
    for ep in range(epochs):
        order = rng.permutation(len(idx))
        tot = 0.0
        for i in range(0, len(order) - bs + 1, bs):
            b = batch([window(eps[idx[j][0]], idx[j][1]) for j in order[i:i + bs]], dev)
            loss = m.loss(*b)
            opt.zero_grad()
            loss.backward()
            opt.step()
            with torch.no_grad():
                for a, p in zip(avg.parameters(), m.parameters()):
                    a.lerp_(p, 1 - ema)
            tot += loss.item()
        print(f"teacher epoch {ep} loss {tot / max(len(order) // bs, 1):.4f}", flush=True)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    avg.save(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--demos", default="data/demos")
    ap.add_argument("--out", default="data/ckpt/teacher.pt")
    ap.add_argument("--epochs", type=int, default=100)
    a = ap.parse_args()
    train(a.demos, a.out, a.epochs)


if __name__ == "__main__":
    main()
