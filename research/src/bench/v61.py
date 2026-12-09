"""SCT v6.1 = v6 (H3) + a shorter evidence window right after a change of motion (iteration 7, candidate T2).

After a stop or a start the heart rate moves several BPM per second, and a 10 s window averages over it. v6.1 detects
the change from a fast (2 s) motion level and, for the next 10 s, uses the same SQI-switched evidence computed on an
8 s window ending at the same time. Everything else (pools, cadence penalty, trackers, reliable flag) is v6.

Change-point: m(t) = 2 s RMS of the chest |a| 0.7-4 Hz signal at the window end (mean over the 3 chest sensors);
|log(m(t) + 0.05) - log(m(t-3) + 0.05)| > 1.0 opens the 8 s mode for t..t+10.
Selected on DEV + NEW only (experiments/runners/transitions_tune.py, transitions_window.py);
held-out result: experiments/runners/transitions_final.py.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import uniform_filter1d

from src.bench import core as C, algos2 as B, v6

WIN_SHORT = 400          # 8 s at 50 Hz
CP = dict(thr=1.0, lag=3, dur=10, floor=0.05)


def fast_motion(c):
    low = np.nan_to_num(c["low"][:, :3].astype(float))
    m = np.sqrt(uniform_filter1d(low ** 2, 100, axis=0, origin=49).mean(1))          # trailing 2 s
    ends = C.win_starts(c) + C.W - 1
    return m[np.minimum(ends, len(m) - 1)]


def boost(fm, p=CP):
    lf = np.log(fm + p["floor"])
    b = np.zeros(len(fm), bool); until = -1
    for t in range(len(fm)):
        if t >= p["lag"] and abs(lf[t] - lf[t - p["lag"]]) > p["thr"]:
            until = t + p["dur"]
        b[t] = t <= until
    return b


def _evidence_win(c, win):
    cm = dict(c); cm["low"] = c["low"][:, :3]
    mot, Ms = C.motion_feats(cm)
    cad = C.G[np.argmax(Ms, 1)]
    near = np.zeros((len(mot), len(C.G)), bool)
    for m in (0.5, 1, 2):
        near |= np.abs(C.G[None] - m * cad[:, None]) <= 0.1 * m * cad[:, None]
    near &= (mot > 0.3)[:, None]
    out = {}
    for pool, parts in (("move", [B._zch(c), c["mf"]]), ("rest", [B._zch(c), c["mf"], c["fb"]])):
        cc = dict(c); cc["_x"] = np.concatenate(parts, axis=1)
        _, has, per = C.channel_maps(cc, ["_x"], win=win)
        q = np.where(near[:, None, :], -np.inf, np.nan_to_num(per, nan=-np.inf)).max(2)
        out[pool] = np.nan_to_num(per[np.arange(len(per)), np.argmax(q, 1)])
    return np.where((mot > 0.3)[:, None], out["move"], out["rest"])


def evidence(c):
    F, has, motv = v6.evidence(c, "H3")
    b = boost(fast_motion(c))
    if b.any():
        F = np.where(b[:, None], _evidence_win(c, WIN_SHORT), F)
    return F, has, motv


def estimate(c):
    F, has, motv = evidence(c)
    hr, conf, D = C.tail(F, has, *motv)
    return C.frame(c, np.where(has, hr, np.nan), conf, D)
