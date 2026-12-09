"""Continuous Local Interval Estimation (Brueser C, Winter S, Leonhardt S. Robust inter-beat interval estimation in
cardiac vibration signals. Physiol Meas 34:123-138, 2013) and its multichannel Bayesian fusion (Brueser C, Diesel J,
Zink MDH, Winter S, Schauerte P, Leonhardt S. Automatic detection of atrial fibrillation in cardiac vibration signals /
'Multi-channel interval estimation', IEEE JBHI 2015).

For every analysis point (every 0.2 s) a window of length 2 * Tmax centred on it is analysed for each candidate
interval N in [Tmin, Tmax] = [0.3, 1.5] s (40-200 bpm):
  modified autocorrelation  S_corr(N) = 1/N sum_{v=0..N} x(v) x(v - N)
  modified AMDF              S_AMDF(N) = 1/N sum_{v=0..N} |x(v) - x(v - N)|        (small = periodic)
  maximum amplitude pairs    S_MAP(N)  = max_{v in 0..N} ( x(v) + x(v - N) )
(v indexes the window from its centre; x(v - N) reaches into the left half). Each function is turned into a pdf over
N (shifted to be non-negative, AMDF inverted, normalised to unit sum) and the three are multiplied (independence
assumption of the paper) -> p(N). Multichannel (2015): product of the channel pdfs. The interval estimate at the point
is argmax p(N).
Signal: chest 20-60 Hz z envelope at 50 Hz, low-passed 0.5-10 Hz (CLIE works on the smooth 'cardiac' waveform).
Per 10 s window: native = 60 / median of the point estimates; evidence = mean log p(N) over the points, on the bpm grid.
"""
from __future__ import annotations

import numpy as np

from src.full.common import ENV_FS, G, Result, bandpass, zscore_map

SOURCE = "Brueser et al. Physiol Meas 2013; IEEE JBHI 2015"
TMIN, TMAX = int(0.3 * ENV_FS), int(1.5 * ENV_FS)
NS = np.arange(TMIN, TMAX + 1)
STEP = int(0.2 * ENV_FS)


def point_pdf(x, c):
    """x signal (1-D), c centre index -> pdf over NS (or None if window out of range)."""
    if c - TMAX < 0 or c + TMAX > len(x):
        return None
    out = []
    for N in NS:
        a = x[c:c + N + 1]; b = x[c - N:c + 1]
        out.append((np.dot(a, b) / N, np.abs(a - b).sum() / N, np.max(a + b)))
    s = np.array(out)
    corr = s[:, 0] - s[:, 0].min(); amdf = s[:, 1].max() - s[:, 1]; mapp = s[:, 2] - s[:, 2].min()
    p = 1.0
    for f in (corr, amdf, mapp):
        p = p * (f / (f.sum() + 1e-12) + 1e-12)
    return p / p.sum()


def run(ctx):
    E = ctx.c["rms_b20"][:, :3].astype(float)
    ok = np.isfinite(E)
    X = np.zeros_like(E)
    for ch in range(3):
        if ok[:, ch].mean() > 0.1:
            e = np.where(ok[:, ch], E[:, ch], np.nanmedian(E[:, ch]))
            X[:, ch] = bandpass(e - e.mean(), 0.5, 10.0, ENV_FS)
    # point pdfs every STEP samples (fused over channels in the log domain)
    m = len(E)
    centres = np.arange(TMAX, m - TMAX, STEP)
    logp = np.full((len(centres), len(NS)), np.nan)
    for k, c in enumerate(centres):
        acc = np.zeros(len(NS)); used = 0
        for ch in range(3):
            if not ok[c - TMAX:c + TMAX, ch].all():
                continue
            sd = X[c - TMAX:c + TMAX, ch].std() + 1e-12
            p = point_pdf(X[:, ch] / sd, c)
            acc += np.log(p); used += 1
        if used:
            logp[k] = acc - np.log(np.exp(acc - acc.max()).sum()) - acc.max()
    nat = np.full(ctx.nw, np.nan); ev = np.zeros((ctx.nw, len(G))); has = np.zeros(ctx.nw, bool)
    bpm_of_N = 60.0 * ENV_FS / NS
    for i in range(ctx.nw):
        b = ctx.end_env[i]; a = b - 500
        sel = (centres >= a + TMAX) & (centres <= b - TMAX)      # the whole local window inside the 10 s window
        L = logp[sel]; L = L[np.isfinite(L).all(1)]
        if len(L) < 5:
            continue
        has[i] = True
        nat[i] = np.median(bpm_of_N[np.argmax(L, 1)])
        ev[i] = zscore_map(np.interp(G, bpm_of_N[::-1], L.mean(0)[::-1]))
    return Result(native=nat, evidence=ev, has=has)


VARIANTS = {"F09_clie_bayes_multich": run}
