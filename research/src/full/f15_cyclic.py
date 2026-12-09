"""Cyclostationary analysis: cyclic modulation spectrum -> cyclic coherence -> enhanced envelope spectrum (EES)
(Antoni J, Xin G, Hamzaoui N. Fast computation of the spectral correlation. MSSP 92:248-277, 2017 - the Fast-SC builds
on the cyclic modulation spectrum (CMS) estimator implemented here; Antoni J. Cyclic spectral analysis in practice,
MSSP 21, 2007 for the coherence and the EES).
 1. STFT of the raw chest z axis (500 Hz): Hann window Nw = 128 (0.256 s, 3.9 Hz resolution), hop R = 10 (50 Hz frame
    rate -> cyclic frequencies up to 25 Hz without aliasing).
 2. CMS: for every spectral frequency f, the DFT over the frames of |X(t, f)|^2 in the 10 s window ->
    CMS(alpha, f); cyclic coherence gamma(alpha, f) = |CMS(alpha, f)| / CMS(0, f).
 3. EES(alpha) = mean over the carrier band f in [10, 60] Hz of gamma(alpha, f)  (integration over f as in the EES).
 4. evidence = EES on the cyclic-frequency grid alpha = bpm / 60, plus harmonic summation 0.5 * EES(2 alpha)
    (the EES of a pulse train has peaks at all multiples); native = argmax of the same.
Channels: EES averaged over the valid chest sensors.
"""
from __future__ import annotations

import numpy as np

from src.full.common import FS, G, Result, zscore_map

SOURCE = "Antoni et al. MSSP 2017 (fast SC / CMS), Antoni MSSP 2007 (EES)"
NWIN, HOP = 128, 10
FR = np.fft.rfftfreq(NWIN, 1 / FS)
BAND = (FR >= 10) & (FR <= 60)
NFR = 500                                                   # frames per 10 s window


def tf_power(x):
    n = (len(x) - NWIN) // HOP + 1
    fr = np.lib.stride_tricks.sliding_window_view(np.nan_to_num(x), NWIN)[::HOP][:n]
    return np.abs(np.fft.rfft(fr * np.hanning(NWIN), axis=1)[:, BAND]) ** 2      # (frames, bands)


def ees(P):
    """P (NFR, nb) -> EES on the bpm grid for alpha and 2 alpha."""
    P = P - 0  # CMS uses the raw squared magnitude
    n = len(P)
    alpha = np.concatenate([G, 2 * G]) / 60
    E = np.exp(-2j * np.pi * np.outer(alpha, np.arange(n)) * HOP / FS)          # (2G, n)
    C = np.abs(E @ P) / (P.sum(0)[None, :] + 1e-30)
    e = C.mean(1)
    return e[: len(G)] + 0.5 * e[len(G):]


def run(ctx):
    nw = ctx.nw
    acc = np.zeros((nw, len(G))); cnt = np.zeros(nw)
    for ch in range(3):
        x = ctx.z_raw[:, ch]
        if np.isnan(x).mean() > 0.9:
            continue
        P = tf_power(x - np.nanmean(x))
        bad = np.isnan(x)
        for i in range(nw):
            b = ctx.end_env[i]; a = b - NFR
            if a < 0 or b > len(P) or bad[a * HOP:b * HOP].mean() > 0.1:
                continue
            acc[i] += ees(P[a:b]); cnt[i] += 1
    has = cnt > 0
    S = acc / np.maximum(cnt, 1)[:, None]
    nat = np.where(has, G[np.argmax(S, 1)], np.nan)
    return Result(native=nat, evidence=np.array([zscore_map(s) for s in S]), has=has)


VARIANTS = {"F15_cyclic_coherence_ees": run}
