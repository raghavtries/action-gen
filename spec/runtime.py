# ctypes binding for c++ action runtime
import ctypes as C
import sys
from pathlib import Path

import numpy as np

from .env import KD, KP
from .nets import ACT

MAX_PLAN = 16
LIB = Path(__file__).resolve().parents[1] / "build" / ("libruntime.dylib" if sys.platform == "darwin" else "libruntime.so")


class Plan(C.Structure):
    _fields_ = [("source", C.c_int32), ("seq", C.c_int32), ("ref_seq", C.c_int32), ("n", C.c_int32),
                ("start", C.c_int64), ("obs_t", C.c_double), ("a", (C.c_float * ACT) * MAX_PLAN)]


class Stats(C.Structure):
    _fields_ = [(k, C.c_int64) for k in ["teacher_in", "student_in", "stale", "rejected", "truncated", "clamped", "holds"]] + \
               [("max_jump", C.c_double)]


D = C.POINTER(C.c_double)
F = C.POINTER(C.c_float)


def dp(x):
    return np.ascontiguousarray(x, np.float64).ctypes.data_as(D)


class Runtime:
    def __init__(self, committed=2, max_spec=6, max_corr=0.15):
        lib = self.lib = C.CDLL(str(LIB))
        lib.rt_create.restype = C.c_void_p
        for k in ["rt_step", "rt_remaining"]:
            getattr(lib, k).restype = C.c_int64
        self.kp, self.kd = KP.astype(np.float64), KD.astype(np.float64)
        self.h = C.c_void_p(lib.rt_create(committed, max_spec, C.c_float(max_corr), dp(self.kp), dp(self.kd)))
        self.tau, self.target, self.obs_t = np.zeros(ACT), np.zeros(ACT), np.zeros(1)

    def reset(self, q):
        self.lib.rt_reset(self.h, dp(q))

    def push(self, source, seq, ref_seq, start, obs_t, actions):
        p = Plan(source=source, seq=seq, ref_seq=ref_seq, n=len(actions), start=start, obs_t=obs_t)
        np.ctypeslib.as_array(p.a)[:len(actions)] = actions
        return bool(self.lib.rt_push(self.h, C.byref(p)))

    def tick(self, q, dq):
        q, dq = np.ascontiguousarray(q, np.float64), np.ascontiguousarray(dq, np.float64)
        hold = self.lib.rt_tick(self.h, dp(q), dp(dq), self.tau.ctypes.data_as(D), self.target.ctypes.data_as(D),
                                self.obs_t.ctypes.data_as(D))
        return self.tau.copy(), bool(hold), float(self.obs_t[0])

    def _read(self, fn, n):
        out = np.zeros((n, ACT), np.float32)
        return out[:fn(self.h, out.ctypes.data_as(F), n)]

    def committed(self, n=MAX_PLAN):
        return self._read(self.lib.rt_committed, n)

    def peek(self, n):
        return self._read(self.lib.rt_peek, n)

    def step(self):
        return self.lib.rt_step(self.h)

    def remaining(self):
        return self.lib.rt_remaining(self.h)

    def seq(self):
        return self.lib.rt_seq(self.h)

    def stats(self):
        s = Stats()
        self.lib.rt_stats(self.h, C.byref(s))
        return {k: getattr(s, k) for k, _ in Stats._fields_}
