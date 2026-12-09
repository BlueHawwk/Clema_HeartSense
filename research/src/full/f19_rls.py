"""Adaptive RLS filter for SCG motion artefacts (Yu S, Liu S. A novel adaptive recursive least squares filter to remove
the motion artifact in seismocardiography. Sensors 20(6):1596, 2020) - implemented from the MDPI full text.
 1. one tri-axial accelerometer left of the sternum, z = dorso-ventral, 800 Hz (here each chest sensor's z, 500 Hz).
 2. primary d(n): z band-passed 1-25 Hz, 32nd-order FIR; reference u(n): the SAME z band-passed 3.5-25 Hz, same FIR
    (identical delay). This single-sensor reference construction is the paper's novelty.
 3. RLS (eq. 1-7), output y = w^T u, error xi = d - y = the heartbeat (SCG) estimate; fixed forgetting factor
    lambda = 0.9908 (paper); filter order M and P(0) = delta I are NOT stated -> M = 16, delta = 100.
 4. AO detection (eq. 9-11): consecutive 0.3 s windows of xi; an AO peak is accepted when min < -0.007, max > 0.01
    (units g) and |t_max - t_min| < 0.02 s; HR = 60 / mean AO-AO interval (here per 10 s window, intervals 0.3-1.5 s).
Evidence (tail mode): ACF score of the squared xi envelope (50 Hz).
Our chest signal is ~10x smaller than the paper's (xi std 0.0006 g), so the absolute AO thresholds never fire ->
F19c (ADAPTATION): thresholds -3.5 sd / +5 sd of the local robust std (the paper's ratio at an assumed 0.002 g std).
F19b (PROJECT ADAPTATION, not the paper): multi-reference RLS with x, y of the same sensor + back z as references.
F25  (PROJECT ADAPTATION in the spirit of DR-MUSIC: RLS + MUSIC; the radar paper was not read): F19b output -> f04.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import butter, firwin, lfilter, sosfilt

from src.data.loader import fill_short_gaps
from src.full import f04_hmusic
from src.full.common import FS, G, Result, envelope_outputs, zscore_map

SOURCE = "Yu & Liu, Sensors 20(6):1596, 2020 (MDPI full text)"
G0 = 9.80665
LAM = 0.9908


def rls(d, U, order=16, lam=LAM, delta=100.0):
    n, R = U.shape
    M = order * R
    P = np.eye(M) * delta; w = np.zeros(M)
    buf = np.zeros((order, R)); e = np.zeros(n)
    for k in range(n):
        buf[1:] = buf[:-1]; buf[0] = U[k]
        u = buf.ravel()
        Pu = P @ u
        g = Pu / (lam + u @ Pu)
        e[k] = d[k] - w @ u
        w += g * e[k]
        P = (P - np.outer(g, Pu)) / lam
        if k % 256 == 0:                              # numerical safeguard (not in the paper): with lambda < 1 and a
            P = 0.5 * (P + P.T)                       # poorly exciting reference P 'winds up' and overflows; keep it
            if not np.isfinite(P).all() or np.trace(P) > 1e6 * M:   # symmetric and reset it when it explodes
                P = np.eye(M) * delta
    return e


def yu_liu(z):
    """z raw (n,) m/s^2 -> xi (n,) in g."""
    x = np.nan_to_num(z - np.nanmean(z)) / G0
    d = lfilter(firwin(33, [1, 25], pass_zero=False, fs=FS), 1, x)
    u = lfilter(firwin(33, [3.5, 25], pass_zero=False, fs=FS), 1, x)
    return rls(d, u[:, None])


def ao_peaks(xi, relative=False):
    L = int(0.3 * FS)
    out = []
    lo_t, hi_t = -0.007, 0.01
    for a in range(0, len(xi) - L, L):
        w = xi[a:a + L]
        if relative:                                   # adaptation: thresholds in units of the local robust std
            ref = xi[max(0, a - 10 * FS):a + L]
            sd = 1.4826 * np.median(np.abs(ref - np.median(ref))) + 1e-12
            lo_t, hi_t = -3.5 * sd, 5.0 * sd
        i0, i1 = int(np.argmin(w)), int(np.argmax(w))
        if w[i0] < lo_t and w[i1] > hi_t and abs(i1 - i0) < 0.02 * FS:
            out.append(a + i1)
    return np.array(out, int)


def _env_out(ctx, E):
    se = E ** 2
    m = len(se) // 10
    se50 = se[: 10 * m].reshape(m, 10, -1).mean(1)
    Wn = np.zeros((ctx.nw, 3, 500)); val = np.zeros((ctx.nw, 3), bool)
    for i in range(ctx.nw):
        b = min(ctx.end_env[i], m); a = b - 500
        if a < 0:
            continue
        w = se50[a:b]
        val[i] = np.isnan(w).mean(0) < 0.1
        Wn[i] = np.nan_to_num(w).T
    return Wn, val


def run(ctx, relative=False):
    E = np.full((len(ctx.seg.t), 3), np.nan); beats = []
    for ch in range(3):
        z = ctx.z_raw[:, ch]
        if np.isnan(z).mean() > 0.9:
            beats.append(np.array([], int)); continue
        xi = yu_liu(z)
        xi[np.isnan(z)] = np.nan
        E[:, ch] = xi
        beats.append(ao_peaks(np.nan_to_num(xi), relative))
    Wn, val = _env_out(ctx, E)
    F, has, _ = envelope_outputs(Wn, val)
    nat = np.full(ctx.nw, np.nan)
    for i in range(ctx.nw):
        b = ctx.end_raw[i]; a = b - 10 * FS
        ib = np.concatenate([np.diff(t[(t >= a) & (t < b)]) for t in beats]) / FS if beats else np.array([])
        ib = ib[(ib >= 0.3) & (ib <= 1.5)]
        if len(ib) >= 3:
            nat[i] = 60 / ib.mean()
    return Result(native=nat, evidence=F, has=has)


# ---------------- project adaptation: multi-reference RLS
SOS = butter(4, (1, 30), btype="bandpass", fs=FS, output="sos")


def multiref_cleaned(ctx):
    acc = fill_short_gaps(ctx.seg.acc, 25)
    nan = np.isnan(acc).any(2)
    X = np.nan_to_num(acc - np.nanmedian(acc, 0))
    Y = sosfilt(SOS, X.reshape(len(X), -1), axis=0).reshape(X.shape)[::5]
    nan = nan[::5]
    out = np.full((len(Y), 3), np.nan)
    for ch in range(3):
        if nan[:, ch].mean() > 0.9:
            continue
        refs = [Y[:, ch, 0], Y[:, ch, 1]] + ([Y[:, 3, 2]] if nan[:, 3].mean() < 0.5 else [])
        U = np.column_stack(refs) / (np.std(refs) + 1e-12)
        d = Y[:, ch, 2] / (Y[:, ch, 2].std() + 1e-12)
        e = rls(d, U, order=16, lam=0.999)
        e[nan[:, ch]] = np.nan
        out[:, ch] = e
    return np.repeat(out, 5, axis=0)[: len(ctx.seg.t)]


def run_multiref(ctx):
    Wn, val = _env_out(ctx, multiref_cleaned(ctx))
    F, has, nat = envelope_outputs(Wn, val)
    return Result(native=nat, evidence=F, has=has)


def run_music(ctx):
    Wn, val = _env_out(ctx, multiref_cleaned(ctx))
    has = val.any(1)
    nat = np.full(ctx.nw, np.nan); ev = np.zeros((ctx.nw, len(G)))
    for i in np.flatnonzero(has):
        xs = [(x - x.mean()) / (x.std() + 1e-12) for x in Wn[i][val[i]]]
        R = sum(f04_hmusic.cov(x) for x in xs) / len(xs)
        J = f04_hmusic.costs(R)
        L, k = np.unravel_index(np.argmin(J), J.shape)
        nat[i] = G[k]; ev[i] = zscore_map(-np.log(J[L] + 1e-30))
    return Result(native=nat, evidence=ev, has=has)


VARIANTS = {"F19_rls_yu_liu": run, "F19c_rls_yu_liu_relthr_adapt": lambda c: run(c, True), "F19b_rls_multiref_adapt": run_multiref, "F25_rls_plus_music_adapt": run_music}
