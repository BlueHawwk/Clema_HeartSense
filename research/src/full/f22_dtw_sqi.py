"""DTW-template signal quality index as channel selector (Zia J, Kimball J, Hersek S, Inan OT. Modeling consistency
using engineered and learned features for SCG quality... / Zia et al., 'A unified framework for quality indexing and
classification of seismocardiogram signals', IEEE JBHI 24(4), 2020: beats are compared to a template with dynamic time
warping; the DTW distance is the quality index).
 1. per 10 s window and chest channel: the v6 envelope (20-60 Hz z) ACF gives the beat period P; beats are segmented
    at envelope maxima at least 0.7 P apart; beat length 0.6 P.
 2. template = median beat of the window (the paper uses a reference template per subject; the within-window median
    keeps the method person-independent).
 3. DTW distance of every beat to the template (Sakoe-Chiba band 10 %, z-normalised beats); SQI = exp(-mean DTW).
 4. fusion: channel ACF-score maps weighted by softmax(SQI / 0.1) (evidence -> common tail); native = argmax of the
    fused map. Compares directly with v6's own quality switch.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import find_peaks

from src.bench import core as C
from src.full.common import ENV_FS, G, Result


SOURCE = "Zia et al. IEEE JBHI 2020"


def dtw(a, b, band):
    n, m = len(a), len(b)
    D = np.full((n + 1, m + 1), np.inf); D[0, 0] = 0
    for i in range(1, n + 1):
        lo, hi = max(1, i - band), min(m, i + band)
        for j in range(lo, hi + 1):
            D[i, j] = (a[i - 1] - b[j - 1]) ** 2 + min(D[i - 1, j], D[i, j - 1], D[i - 1, j - 1])
    return np.sqrt(D[n, m]) / n


def sqi(env, Pbpm):
    P = ENV_FS * 60 / Pbpm
    pk, _ = find_peaks(env, distance=max(1, int(0.7 * P)))
    Lb = max(8, int(0.6 * P)); pre = Lb // 3
    beats = [env[p - pre:p - pre + Lb] for p in pk if p - pre >= 0 and p - pre + Lb <= len(env)]
    if len(beats) < 3:
        return 0.0
    B = np.array(beats); B = (B - B.mean(1, keepdims=True)) / (B.std(1, keepdims=True) + 1e-12)
    T = np.median(B, 0)
    return float(np.exp(-np.mean([dtw(b, T, max(1, Lb // 10)) for b in B])))


def run(ctx):
    X = ctx.c["rms_b20"][:, :3].astype(float)
    F = np.zeros((ctx.nw, len(G))); has = np.zeros(ctx.nw, bool); nat = np.full(ctx.nw, np.nan)
    for i in range(ctx.nw):
        a = ctx.starts[i]
        d, v = C.prep(X[a:a + C.W])
        if not v.any():
            continue
        S = C.acf_score(d)
        q = np.array([sqi(d[:, ch], G[np.argmax(S[ch])]) if v[ch] else -np.inf for ch in range(3)])
        w = np.exp((q - q[v].max()) / 0.1) * v; w /= w.sum()
        F[i] = (w[:, None] * np.where(v[:, None], S, 0)).sum(0); has[i] = True
        nat[i] = G[np.argmax(F[i])]
    return Result(native=nat, evidence=F, has=has)


VARIANTS = {"F22_dtw_sqi_fusion": run}
