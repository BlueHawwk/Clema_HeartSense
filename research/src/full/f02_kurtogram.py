"""Fast kurtogram (Antoni J. Fast computation of the kurtogram for the detection of transient faults. MSSP 21:108-124,
2007) + envelope analysis of the selected band.

Steps
 1. 1/3-binary tree of band-pass filters: level k splits [0, fs/2] into 2^k bands; intermediate levels k + 0.6 into
    3 * 2^(k-1) bands (here k = 1..5 and 1.6..4.6 on the raw chest z axis at 500 Hz -> 59 bands down to 7.8 Hz).
    The paper implements the tree with decimated quasi-analytic FIR filters; here each band is obtained with the
    equivalent ideal analytic band-pass in the FFT domain (same partition, no decimation).
 2. spectral kurtosis of each band: SK = <|c|^4> / <|c|^2>^2 - 2 of the complex envelope c, per 10 s window.
 3. band with maximum SK -> squared envelope (|c|^2, here averaged to 50 Hz) -> envelope spectrum / ACF.
Native = peak of the summed envelope spectra in 40-200 bpm; evidence = ACF score (common tail).
"""
from __future__ import annotations

import numpy as np

from src.full.common import FS, G, Result, envelope_outputs

SOURCE = "Antoni J. MSSP 21(1):108-124, 2007"
DEC, N = 10, 500


def bands(fs=FS, kmax=5):
    out = []
    for k in range(1, kmax + 1):
        w = fs / 2 / 2 ** k
        out += [(i * w, (i + 1) * w) for i in range(2 ** k)]
        if k < kmax:
            w3 = fs / 2 / (3 * 2 ** (k - 1)) if k > 1 else fs / 2 / 3
            out += [(i * w3, (i + 1) * w3) for i in range(int(round(fs / 2 / w3)))]
    return sorted(set((round(a, 3), round(b, 3)) for a, b in out if a >= 1.0 or b > 10))


BANDS = bands()


def band_signals(x):
    n = len(x)
    nfft = 1 << int(np.ceil(np.log2(n)))
    X = np.fft.fft(np.nan_to_num(x - np.nanmean(x)), nfft)
    f = np.fft.fftfreq(nfft, 1 / FS)
    m = n // DEC
    c2, c4, se = [], [], []
    for lo, hi in BANDS:
        H = ((f >= lo) & (f < hi)).astype(float) * 2
        c = np.fft.ifft(X * H)[: m * DEC]
        p = np.abs(c) ** 2
        c2.append(p.reshape(m, DEC).sum(1)); c4.append((p ** 2).reshape(m, DEC).sum(1)); se.append(p.reshape(m, DEC).mean(1))
    return np.cumsum(np.c_[np.zeros(len(BANDS)), np.array(c2)], 1), np.cumsum(np.c_[np.zeros(len(BANDS)), np.array(c4)], 1), np.array(se)


def run(ctx):
    nw = ctx.nw
    Wn = np.zeros((nw, 3, N)); val = np.zeros((nw, 3), bool)
    for ch in range(3):
        x = ctx.z_raw[:, ch]
        if np.isnan(x).mean() > 0.9:
            continue
        C2, C4, SE = band_signals(x)
        nanm = np.isnan(x[: SE.shape[1] * DEC]).reshape(-1, DEC).any(1)
        for i in range(nw):
            b = ctx.end_env[i]; a = b - N
            if a < 0 or b > SE.shape[1] or nanm[a:b].mean() > 0.1:
                continue
            m2 = (C2[:, b] - C2[:, a]) / (N * DEC); m4 = (C4[:, b] - C4[:, a]) / (N * DEC)
            sk = m4 / (m2 ** 2 + 1e-30) - 2
            k = int(np.argmax(sk))
            Wn[i, ch] = SE[k, a:b]; val[i, ch] = True
    F, has, nat = envelope_outputs(Wn, val)
    return Result(native=nat, evidence=F, has=has)


VARIANTS = {"F02_fast_kurtogram": run}
