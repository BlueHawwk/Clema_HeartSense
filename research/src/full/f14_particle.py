"""Particle-filter heart-rate tracking (sequential importance resampling; Arulampalam MS et al., A tutorial on particle
filters, IEEE TSP 50(2), 2002; harmonic-likelihood HR tracking as in Nathan V, Jafari R, 'Particle filtering and sensor
fusion for robust heart rate monitoring using wearable sensors', IEEE JBHI 22(6), 2018).
State x_t = (HR, dHR). Dynamics: HR_t = HR_{t-1} + dHR_{t-1} + w, dHR_t = 0.9 dHR_{t-1} + v, w ~ N(0, s_w),
s_w = 1.5 bpm/s at rest, 3 bpm/s when moving (same split as the v4 HMM), v ~ N(0, 0.3).
Likelihood: exp(beta * (E_t(HR) - max E_t)) with E_t = the v6 evidence after the cadence penalty (identical to what
the v6 HMM sees) -> this isolates the TRACKER: PF vs the grid HMM of v6, same observations.
2000 particles, systematic resampling when N_eff < N/2, 1 % uniform re-injection (same 'mix' as the HMM).
Native = posterior mean (and MAP variant). No evidence output (the tracker itself is the method).
"""
from __future__ import annotations

import numpy as np

from src.bench import core as C, v6
from src.full.common import G, Result

SOURCE = "Arulampalam et al. 2002; Nathan & Jafari, IEEE JBHI 2018"
NP = 2000


def run(ctx, est="mean", seed=0):
    rng = np.random.default_rng(seed)
    F, has, _ = v6.evidence(ctx.c, "H3")
    p = C.V4
    E = F - p["cad_pen"] * ctx.near_cadence(p["cad_tol"])
    hr = rng.normal(90, 30, NP).clip(40, 200); d = np.zeros(NP); w = np.ones(NP) / NP
    out = np.full(ctx.nw, np.nan)
    for t in range(ctx.nw):
        sw = 3.0 if ctx.moving[t] else 1.5
        hr = (hr + d + rng.normal(0, sw, NP)); d = 0.9 * d + rng.normal(0, 0.3, NP)
        k = rng.random(NP) < 0.01
        hr[k] = rng.uniform(40, 200, k.sum())
        hr = np.clip(hr, 40, 200)
        if has[t]:
            L = np.exp(p["beta"] * (np.interp(hr, G, E[t]) - E[t].max()))
            w = w * L; w /= w.sum()
        if est == "mean":
            out[t] = np.sum(w * hr)
        else:
            h, _ = np.histogram(hr, bins=np.arange(39.5, 201.5), weights=w); out[t] = 40 + np.argmax(h)
        if 1 / np.sum(w ** 2) < NP / 2:
            pos = (rng.random() + np.arange(NP)) / NP
            idx = np.minimum(np.searchsorted(np.cumsum(w), pos), NP - 1)
            hr, d, w = hr[idx], d[idx], np.ones(NP) / NP
    return Result(native=out, evidence=None, has=np.ones(ctx.nw, bool))


VARIANTS = {"F14_particle_filter_mean": run, "F14b_particle_filter_map": lambda c: run(c, "map")}
