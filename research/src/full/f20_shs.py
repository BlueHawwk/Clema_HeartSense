"""Subharmonic summation (Hermes DJ. Measurement of pitch by subharmonic summation. JASA 83(1):257-264, 1988).
 1. spectrum of the 10 s chest envelope window (Hann, 4096 FFT), mean over valid chest channels;
 2. spectral peak enhancement as in the paper: only local maxima are kept (each peak widened by a raised-cosine of
    +-2 bins), the rest set to zero; 'auditory sensitivity' weighting omitted (not applicable);
 3. logarithmic frequency axis, H(s) = sum_{n=1..N} h^(n-1) P(s + log2 n), N = 15 harmonics (up to 25 Hz),
    compression h = 0.84 (paper value);
 4. pitch = argmax H over 40-200 bpm (native); evidence = H on the grid.
"""
from __future__ import annotations

import numpy as np

from src.full.common import ENV_FS, G, Result, env_windows, zscore_map

SOURCE = "Hermes, JASA 1988"
NFFT, H, NH = 4096, 0.84, 15
F = np.fft.rfftfreq(NFFT, 1 / ENV_FS)


def shs(P):
    pk = np.flatnonzero((P[1:-1] > P[:-2]) & (P[1:-1] >= P[2:])) + 1
    Q = np.zeros_like(P)
    for k in pk:
        for o, w in zip(range(-2, 3), (0.25, 0.75, 1.0, 0.75, 0.25)):
            if 0 <= k + o < len(P):
                Q[k + o] = max(Q[k + o], w * P[k])
    f0 = G / 60
    out = np.zeros(len(G))
    for n in range(1, NH + 1):
        fn = n * f0
        out += np.where(fn < ENV_FS / 2, H ** (n - 1) * np.interp(fn, F, Q), 0)
    return out


def run(ctx):
    Xw, val = env_windows(ctx)
    has = val.any(1)
    hann = np.hanning(Xw.shape[2])
    nat = np.full(ctx.nw, np.nan); ev = np.zeros((ctx.nw, len(G)))
    for i in np.flatnonzero(has):
        P = (np.abs(np.fft.rfft(Xw[i][val[i]] * hann, NFFT, axis=1))).mean(0)
        S = shs(P)
        nat[i] = G[np.argmax(S)]; ev[i] = zscore_map(S)
    return Result(native=nat, evidence=ev, has=has)


VARIANTS = {"F20_subharmonic_summation": run}
