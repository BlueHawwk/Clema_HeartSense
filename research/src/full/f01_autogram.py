"""Autogram (Moshrefzadeh A, Fasana A. The Autogram: an effective approach for selecting the optimal demodulation band
in rolling element bearings diagnosis. MSSP 105:294-318, 2018).

Steps (paper -> here)
 1. MODWPT of the raw signal into all nodes of levels 1..J (here: raw chest z axis, 500 Hz, J = 5 -> narrowest band
    7.8 Hz; wavelet db6 - the wavelet of the paper could not be checked, the full text was not accessible).
 2. squared envelope of every node (|analytic signal|^2); here averaged to 50 Hz (block mean of 10 samples, which
    keeps the 0.6-25 Hz content where heart rate lives) to make the per-window search affordable.
 3. unbiased autocorrelation of the squared envelope, R(q) = 1/(N-q) sum SE(n) SE(n+q), mean removed, lags
    q = 1 .. N/2 (here per 10 s window).
 4. kurtosis of the autocorrelation:  Upper = values above the ACF mean, Lower = below, Combined = all.
    K = n sum (r - m)^4 / (sum (r - m)^2)^2 over the selected values.
 5. the node with maximum kurtosis is selected; the 'enhanced' envelope spectrum is the Fourier transform of the
    autocorrelation with values below its mean set to zero (Upper variant), read out as the peak in 40-200 bpm.
Per channel and per window; native = peak of the summed enhanced spectra of the 3 chest sensors;
evidence = ACF score of the selected node's squared envelope (same read-out as v6) -> common tail.
"""
from __future__ import annotations

import numpy as np

from src.full import modwpt
from src.full.common import ENV_FS, FS, G, Result, envelope_outputs

SOURCE = "Moshrefzadeh A, Fasana A. MSSP 105:294-318, 2018"
DEPTH, DEC, N = 5, 10, 500


def node_envelopes(x, depth=DEPTH):
    """x raw (n,) -> dict node -> squared envelope at 50 Hz (m,)"""
    n = len(x)
    nfft = 1 << int(np.ceil(np.log2(n + 64)))
    X = np.fft.fft(np.nan_to_num(x - np.nanmean(x)), nfft)
    R = modwpt.responses(nfft, "db6", depth)
    pos = np.zeros(nfft); pos[1:nfft // 2] = 2; pos[0] = 1
    m = n // DEC
    out = {}
    for node, H in R.items():
        a = np.fft.ifft(X * H * pos)[:n]
        se = np.abs(a) ** 2
        out[node] = se[: m * DEC].reshape(m, DEC).mean(1)
    return out


def kurt(r):
    m = r.mean(); d = r - m
    den = (d ** 2).sum() ** 2
    return len(r) * (d ** 4).sum() / den if den > 0 else 0.0


def autogram_select(SEw, variant):
    """SEw: (nodes, N) window of squared envelopes -> index of best node, its thresholded ACF."""
    d = SEw - SEw.mean(1, keepdims=True)
    n = d.shape[1]
    Fd = np.fft.rfft(d, 2 * n, axis=1)
    ac = np.fft.irfft(Fd * np.conj(Fd), axis=1)[:, 1:n // 2] / (n - np.arange(1, n // 2))[None, :]
    best, bk = 0, -1.0
    for k, r in enumerate(ac):
        m = r.mean()
        sel = r[r > m] if variant == "upper" else (r[r < m] if variant == "lower" else r)
        kk = kurt(sel) if len(sel) > 3 else 0.0
        if kk > bk:
            bk, best = kk, k
    r = ac[best]
    rt = np.where(r > r.mean(), r - r.mean(), 0.0) if variant != "lower" else r - r.mean()
    return best, rt


def run(ctx, variant="upper"):
    nw = ctx.nw
    Wn = np.zeros((nw, 3, N)); val = np.zeros((nw, 3), bool)
    spec = np.zeros((nw, len(G)))
    for ch in range(3):
        x = ctx.z_raw[:, ch]
        if np.isnan(x).mean() > 0.9:
            continue
        env = node_envelopes(x)
        nodes = list(env)
        SE = np.stack([env[k] for k in nodes])                      # (nodes, m)
        nanm = np.isnan(x[: SE.shape[1] * DEC]).reshape(-1, DEC).any(1)
        for i in range(nw):
            b = ctx.end_env[i]; a = b - N
            if a < 0 or b > SE.shape[1] or nanm[a:b].mean() > 0.1:
                continue
            k, rt = autogram_select(SE[:, a:b], variant)
            Wn[i, ch] = SE[k, a:b]; val[i, ch] = True
            lag = np.arange(1, len(rt) + 1)
            f = ENV_FS * 60 / lag                                   # enhanced spectrum by direct DFT on the bpm grid
            spec[i] += np.abs(np.exp(-2j * np.pi * np.outer(G / 60 / ENV_FS, lag)) @ rt)
    F, has, _ = envelope_outputs(Wn, val)
    nat = np.where(has, G[np.argmax(spec, 1)], np.nan)
    return Result(native=nat, evidence=F, has=has)


VARIANTS = {"F01_autogram_upper": lambda c: run(c, "upper"),
            "F01b_autogram_combined": lambda c: run(c, "combined"),
            "F01c_autogram_lower": lambda c: run(c, "lower")}
