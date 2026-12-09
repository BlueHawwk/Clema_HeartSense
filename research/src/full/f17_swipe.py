"""SWIPE' (Camacho A, Harris JG. A sawtooth waveform inspired pitch estimator for speech and music. JASA 124(3), 2008).
 * candidate pitches f on the grid; for each, the spectrum is taken with a Hann window whose length is 8 periods
   (window sizes are powers of two; the score is interpolated between the two closest window sizes, as in SWIPE),
   50 % overlap, magnitude -> square root ('loudness'), spectra averaged over the frames inside the 10 s window
   (window longer than 10 s -> the 10 s window, the largest available).
 * kernel (SWIPE', prime harmonics only): for harmonics k in {1} U primes, k f <= fmax: a positive cosine lobe
   cos(2 pi q/f) for |q/f - k| <= 1/4 and negative lobes (1/2) cos(2 pi q/f) for 1/4 < |q/f - k| <= 3/4, each weighted
   1/sqrt(q); the kernel is normalised to unit norm and correlated with the normalised sqrt-spectrum.
 * pitch = argmax of the score (strength); evidence = score on the grid.
Signal: mean of the chest 20-60 Hz z envelopes at 50 Hz (fmax for the kernel = 12 Hz).
The ERB frequency scale of the paper is replaced by a linear scale (ERBs model hearing; irrelevant here).
"""
from __future__ import annotations

import numpy as np

from src.full.common import ENV_FS, G, Result, env_windows, zscore_map

SOURCE = "Camacho & Harris, JASA 2008 (SWIPE')"
PRIMES = [1, 2, 3, 5, 7, 11, 13, 17, 19, 23]
FMAX = 12.0
SIZES = [2 ** p for p in range(6, 10)]                  # 64..512 samples (1.3..10.2 s)


def kernel(f, q):
    K = np.zeros_like(q)
    r = q / f
    for k in PRIMES:
        if k * f > FMAX:
            break
        d = np.abs(r - k)
        K += np.where(d <= 0.25, np.cos(2 * np.pi * r), 0) + np.where((d > 0.25) & (d <= 0.75), 0.5 * np.cos(2 * np.pi * r), 0)
    K = K / np.sqrt(np.maximum(q, 1e-3))
    K[q < 0.75 * f] = 0
    return K / (np.linalg.norm(K) + 1e-12)


def sqrt_spec(x, wl, nfft=4096):
    wl = min(wl, len(x)); hop = wl // 2
    fr = np.lib.stride_tricks.sliding_window_view(x, wl)[::hop]
    S = np.abs(np.fft.rfft((fr - fr.mean(1, keepdims=True)) * np.hanning(wl), nfft, axis=1)).mean(0)
    return np.sqrt(S)


QF = np.fft.rfftfreq(4096, 1 / ENV_FS)
KER = np.array([kernel(g / 60, QF) for g in G])


def scores(x):
    out = {}
    for wl in SIZES:
        s = sqrt_spec(x, wl)
        s = s / (np.linalg.norm(s) + 1e-12)
        out[wl] = KER @ s
    ideal = 8 * ENV_FS * 60 / G                              # 8 periods, samples
    lw = np.log2(np.clip(ideal, SIZES[0], SIZES[-1]))
    lo = np.floor(lw).astype(int); hi = np.minimum(lo + 1, int(np.log2(SIZES[-1])))
    a = lw - lo
    S_lo = np.array([out[2 ** l][k] for k, l in enumerate(lo)]); S_hi = np.array([out[2 ** h][k] for k, h in enumerate(hi)])
    return (1 - a) * S_lo + a * S_hi


def run(ctx):
    Xw, val = env_windows(ctx)
    has = val.any(1)
    nat = np.full(ctx.nw, np.nan); ev = np.zeros((ctx.nw, len(G)))
    for i in np.flatnonzero(has):
        x = Xw[i][val[i]].mean(0)
        S = scores(x)
        nat[i] = G[np.argmax(S)]
        ev[i] = zscore_map(S)
    return Result(native=nat, evidence=ev, has=has)


VARIANTS = {"F17_swipe_prime": run}
