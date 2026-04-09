# shared encoders film unet and noise schedule
import math

import numpy as np
import torch
from torch import nn

ACT = 4
PROP = 2 * ACT + 1


def prop_vec(o):
    return np.concatenate([o["q"], o["dq"], [o["contact"]]]).astype(np.float32)


class Cnn(nn.Module):
    def __init__(self, width=32, out=128):
        super().__init__()
        w = width
        self.net = nn.Sequential(nn.Conv2d(3, w, 5, 2, 2), nn.GroupNorm(8, w), nn.Mish(),
                                 nn.Conv2d(w, 2 * w, 3, 2, 1), nn.GroupNorm(8, 2 * w), nn.Mish(),
                                 nn.Conv2d(2 * w, 2 * w, 3, 2, 1), nn.GroupNorm(8, 2 * w), nn.Mish(),
                                 nn.Conv2d(2 * w, 2 * w, 3, 2, 1), nn.Mish())
        self.keys = nn.Conv2d(2 * w, 16, 1)
        self.out = nn.Linear(32, out)

    def forward(self, img):
        x = img.float() / 255 if img.dtype == torch.uint8 else img
        h = self.keys(self.net(x.permute(0, 3, 1, 2)))
        B, K, H, W = h.shape
        p = torch.softmax(h.flatten(2), -1).view(B, K, H, W)
        ys, xs = torch.linspace(-1, 1, H, device=h.device), torch.linspace(-1, 1, W, device=h.device)
        kp = torch.cat([(p.sum(3) * ys).sum(2), (p.sum(2) * xs).sum(2)], 1)
        return self.out(kp)


class SinEmb(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, t):
        half = self.dim // 2
        f = torch.exp(torch.arange(half, device=t.device) * -(math.log(10000) / (half - 1)))
        e = t.float()[:, None] * f[None]
        return torch.cat([e.sin(), e.cos()], -1)


class Conv(nn.Module):
    def __init__(self, a, b, k=5):
        super().__init__()
        self.net = nn.Sequential(nn.Conv1d(a, b, k, padding=k // 2), nn.GroupNorm(8, b), nn.Mish())

    def forward(self, x):
        return self.net(x)


class FiLMRes(nn.Module):
    def __init__(self, a, b, cond):
        super().__init__()
        self.c0, self.c1 = Conv(a, b), Conv(b, b)
        self.film = nn.Sequential(nn.Mish(), nn.Linear(cond, 2 * b))
        self.res = nn.Conv1d(a, b, 1) if a != b else nn.Identity()

    def forward(self, x, c):
        s, sh = self.film(c).chunk(2, -1)
        return self.c1(self.c0(x) * (1 + s[..., None]) + sh[..., None]) + self.res(x)


class Unet1D(nn.Module):
    def __init__(self, cin, cout, cond, dims=(64, 128, 256), tdim=64):
        super().__init__()
        self.temb = nn.Sequential(SinEmb(tdim), nn.Linear(tdim, tdim * 4), nn.Mish(), nn.Linear(tdim * 4, tdim))
        c = tdim + cond
        io = list(zip([cin, *dims[:-1]], dims))
        self.downs = nn.ModuleList(nn.ModuleList([FiLMRes(a, b, c), FiLMRes(b, b, c),
                                                  nn.Conv1d(b, b, 3, 2, 1) if i < len(io) - 1 else nn.Identity()])
                                   for i, (a, b) in enumerate(io))
        self.mid = nn.ModuleList([FiLMRes(dims[-1], dims[-1], c), FiLMRes(dims[-1], dims[-1], c)])
        self.ups = nn.ModuleList(nn.ModuleList([FiLMRes(b * 2, a, c), FiLMRes(a, a, c), nn.ConvTranspose1d(a, a, 4, 2, 1)])
                                 for a, b in reversed(io[1:]))
        self.out = nn.Sequential(Conv(dims[0], dims[0]), nn.Conv1d(dims[0], cout, 1))

    def forward(self, x, t, cond):
        x = x.transpose(1, 2)
        g = torch.cat([self.temb(t), cond], -1)
        skips = []
        for r0, r1, down in self.downs:
            x = r1(r0(x, g), g)
            skips.append(x)
            x = down(x)
        for r in self.mid:
            x = r(x, g)
        for r0, r1, up in self.ups:
            x = up(r1(r0(torch.cat([x, skips.pop()], 1), g), g))
        return self.out(x).transpose(1, 2)


def cosine_ab(K, s=0.008):
    t = np.linspace(0, K, K + 1) / K
    ab = np.cos((t + s) / (1 + s) * np.pi / 2) ** 2
    return torch.tensor(np.cumprod(1 - np.clip(1 - ab[1:] / ab[:-1], 0, 0.999)), dtype=torch.float32)


def device():
    return "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
