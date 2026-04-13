# small student predicting bounded corrections to teacher reference
import torch
from torch import nn

from .nets import ACT, PROP, Cnn

S_HIST, S_HORIZON = 4, 4


class Student(nn.Module):
    def __init__(self, max_corr=0.15, hid=128):
        super().__init__()
        self.max_corr = max_corr
        self.cnn = Cnn(16, 64)
        self.tcn = nn.Sequential(nn.Conv1d(PROP, 32, 3, padding=1), nn.Mish(), nn.Conv1d(32, 32, 3, padding=1), nn.Mish())
        self.trunk = nn.Sequential(nn.Linear(64 + 32 * S_HIST + 2 + S_HORIZON * ACT, hid), nn.Mish(), nn.Linear(hid, hid), nn.Mish())
        self.head = nn.Linear(hid, S_HORIZON * ACT)
        for k, n in [("p_mean", PROP), ("p_std", PROP)]:
            self.register_buffer(k, torch.zeros(n) if "mean" in k else torch.ones(n))

    def forward(self, img, prop, goal, ref):
        p = ((prop - self.p_mean) / self.p_std).transpose(1, 2)
        h = self.trunk(torch.cat([self.cnn(img), self.tcn(p).flatten(1), goal, ref.flatten(1)], -1))
        corr = self.max_corr * torch.tanh(self.head(h)).view(-1, S_HORIZON, ACT)
        return ref + corr, h

    def save(self, path):
        torch.save(dict(state=self.state_dict(), max_corr=self.max_corr), path)

    @classmethod
    def load(cls, path, dev="cpu"):
        ck = torch.load(path, map_location=dev)
        m = cls(ck["max_corr"])
        m.load_state_dict(ck["state"])
        return m.to(dev).eval()
