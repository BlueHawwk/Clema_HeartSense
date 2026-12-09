"""YIN (de Cheveigne A, Kawahara H. YIN, a fundamental frequency estimator for speech and music. JASA 111(4), 2002),
all six steps.
 1-2. difference function d(tau) = sum_{j=1..W} (x_j - x_{j+tau})^2, W = N - tau_max (here per channel, 10 s window,
      tau_max = 1.5 s, chest 20-60 Hz z envelope at 50 Hz, detrended).
 3.   cumulative mean normalised difference d'(tau) = d(tau) / ((1/tau) sum_{j<=tau} d(j)), d'(0) = 1.
 4.   absolute threshold 0.1: the first tau (>= tau_min) whose d' dip goes below threshold, else the global minimum.
 5.   parabolic interpolation of d' around the chosen lag.
 6.   best local estimate: re-run steps 3-5 at shifted analysis positions within +-tau_max/2 (here 5 shifts of the
      integration window) and keep the estimate with the smallest d'.
Multichannel: the channel with the smallest d' at its estimate wins. Evidence: 1 - mean_c d'_c on the bpm grid.
"""
from __future__ import annotations

import numpy as np

from src.full.common import ENV_FS, G, Result, env_windows, lag_to_grid, zscore_map

SOURCE = "de Cheveigne & Kawahara, JASA 2002"
TMIN, TMAX, THR = int(0.3 * ENV_FS), int(1.5 * ENV_FS), 0.1


def cmnd(x, start, W):
    d = np.array([np.sum((x[start:start + W] - x[start + t:start + t + W]) ** 2) for t in range(TMAX + 2)])
    out = np.ones_like(d)
    cs = np.cumsum(d[1:])
    out[1:] = d[1:] * np.arange(1, len(d)) / (cs + 1e-12)
    return out


def pick(dp):
    cand = np.flatnonzero(dp[TMIN:TMAX + 1] < THR)
    if len(cand):
        t = TMIN + cand[0]
        while t + 1 <= TMAX and dp[t + 1] < dp[t]:
            t += 1
    else:
        t = TMIN + int(np.argmin(dp[TMIN:TMAX + 1]))
    if TMIN < t < TMAX + 1:
        a, b, c = dp[t - 1], dp[t], dp[t + 1]
        den = a - 2 * b + c
        sh = 0.5 * (a - c) / den if den > 0 else 0.0
    else:
        sh = 0.0
    return t + np.clip(sh, -1, 1), dp[t]


def run(ctx):
    Xw, val = env_windows(ctx)
    has = val.any(1)
    N = Xw.shape[2]; W = N - TMAX - 2 - TMAX // 2
    nat = np.full(ctx.nw, np.nan); ev = np.zeros((ctx.nw, len(G)))
    for i in np.flatnonzero(has):
        best = (np.inf, np.nan); dsum = 0
        for x in Xw[i][val[i]]:
            for s in np.linspace(0, TMAX // 2, 5).astype(int):
                dp = cmnd(x, s, W)
                tau, v = pick(dp)
                if v < best[0]:
                    best = (v, tau)
                if s == 0:
                    dsum = dsum + dp
        nat[i] = 60 * ENV_FS / best[1]
        ev[i] = zscore_map(1 - lag_to_grid(dsum / val[i].sum()))
    return Result(native=nat, evidence=ev, has=has)


VARIANTS = {"F16_yin": run}
