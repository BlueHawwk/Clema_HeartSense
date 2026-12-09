"""STA/LTA event detection (seismology: Allen RV, Automatic earthquake recognition and timing from single traces,
BSSA 68(5), 1978; Trnkoczy A, 'Understanding and parameter setting of STA/LTA trigger algorithm', NMSOP 2012) applied
to heartbeats.
 1. characteristic function CF = squared 20-60 Hz chest z (500 Hz) - the classic energy CF.
 2. STA = 0.05 s and LTA = 1.0 s causal moving averages; ratio = STA/LTA.
 3. trigger when ratio > 2.5 (on), re-arm when ratio < 1.5 (off), minimum 0.3 s between triggers (refractory).
 4. per 10 s window and channel: IBIs 0.3-1.5 s; the channel with the lowest IBI IQR is used;
    HR = 60 / median IBI (native); evidence = kernel density of instantaneous HR (common tail).
"""
from __future__ import annotations

import numpy as np

from src.full.common import FS, G, Result, zscore_map

SOURCE = "Allen 1978; Trnkoczy 2012 (STA/LTA)"
NSTA, NLTA, ON, OFF, REF = int(0.05 * FS), int(1.0 * FS), 2.5, 1.5, int(0.3 * FS)


def triggers(x):
    cf = np.nan_to_num(x) ** 2
    cs = np.cumsum(np.r_[0, cf])
    sta = np.zeros_like(cf); lta = np.zeros_like(cf)
    sta[NSTA:] = (cs[NSTA + 1:] - cs[1:-NSTA]) / NSTA
    lta[NLTA:] = (cs[NLTA + 1:] - cs[1:-NLTA]) / NLTA
    r = sta / (lta + 1e-30)
    r[:NLTA] = 0
    out, armed, last = [], True, -REF
    for k in np.flatnonzero((r > ON) | (r < OFF)):
        if armed and r[k] > ON and k - last >= REF:
            out.append(k); last = k; armed = False
        elif not armed and r[k] < OFF:
            armed = True
    return np.array(out, int)


def run(ctx):
    X = ctx.z_band(20, 60)
    trig = [triggers(X[:, ch]) if np.isfinite(X[:, ch]).mean() > 0.1 else np.array([], int) for ch in range(3)]
    nat = np.full(ctx.nw, np.nan); ev = np.zeros((ctx.nw, len(G))); has = np.zeros(ctx.nw, bool)
    for i in range(ctx.nw):
        b = ctx.end_raw[i]; a = b - 10 * FS
        best = None
        for t in trig:
            ibi = np.diff(t[(t >= a) & (t < b)]) / FS
            ibi = ibi[(ibi >= 0.3) & (ibi <= 1.5)]
            if len(ibi) < 4:
                continue
            q = np.subtract(*np.percentile(ibi, [75, 25]))
            if best is None or q < best[0]:
                best = (q, ibi)
        if best is None:
            continue
        hr = 60 / best[1]
        nat[i] = np.median(hr); has[i] = True
        ev[i] = zscore_map(np.exp(-0.5 * ((G[None] - hr[:, None]) / 3) ** 2).sum(0))
    return Result(native=nat, evidence=ev, has=has)


VARIANTS = {"F24_sta_lta_beats": run}
