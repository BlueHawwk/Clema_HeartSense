"""Harmonic MUSIC (Christensen MG, Jakobsson A, Jensen SH. Joint high-resolution fundamental frequency and order
estimation. IEEE TASLP 15(5):1635-1644, 2007), as used for radar vital signs in Hsieh et al. arXiv:2408.01951.

 1. sub-vectors of length M from the window (N = 500 at 50 Hz), sample covariance R = 1/(N-M+1) sum x_m x_m^T,
    averaged over the valid chest channels (multichannel covariance); forward-backward averaging is NOT used (not in
    the source paper). M = 100 (2 s, so that 2 L < M for L <= 6).
 2. eigen-decomposition; for order L the noise subspace G_L = eigenvectors M-2L+1..M (real signal -> 2L signal dims).
 3. cost J(w0, L) = ||Z_L(w0)^H G_L||_F^2 / (M L (M - 2L))  (the normalisation of Christensen et al. that makes
    costs of different orders comparable); joint estimate (w0, L) = argmin.
 4. evidence on the grid: -log J(w0, L*) with L* the jointly selected order.
"""
from __future__ import annotations

import numpy as np

from src.full.common import ENV_FS, G, Result, env_windows, zscore_map

SOURCE = "Christensen, Jakobsson, Jensen. IEEE TASLP 2007; Hsieh et al. arXiv:2408.01951"
M, LMAX = 100, 6
W0 = 2 * np.pi * G / 60 / ENV_FS
m = np.arange(M)
ZH = [np.exp(1j * l * np.outer(W0, m)) for l in range(1, LMAX + 1)]       # (G, M) per harmonic
LOK = np.array([[l * g / 60 < ENV_FS / 2 - 0.5 for l in range(1, LMAX + 1)] for g in G])


def cov(x):
    S = np.lib.stride_tricks.sliding_window_view(x, M)                   # (N-M+1, M)
    return S.T @ S / len(S)


def costs(R):
    w, V = np.linalg.eigh(R)                                              # ascending eigenvalues
    J = np.full((LMAX, len(G)), np.inf)
    acc = np.zeros(len(G))
    P = [np.abs(z.conj() @ V) ** 2 for z in ZH]                           # (G, M) projections per harmonic
    for L in range(1, LMAX + 1):
        noise = slice(0, M - 2 * L)
        acc = sum(P[l][:, noise].sum(1) for l in range(L))
        J[L - 1] = np.where(LOK[:, L - 1], acc / (M * L * (M - 2 * L)), np.inf)
    return J


def run(ctx):
    Xw, val = env_windows(ctx)
    has = val.any(1)
    nat = np.full(ctx.nw, np.nan); ev = np.zeros((ctx.nw, len(G)))
    for i in np.flatnonzero(has):
        R = sum(cov(x) for x in Xw[i][val[i]]) / val[i].sum()
        J = costs(R)
        L, k = np.unravel_index(np.argmin(J), J.shape)
        nat[i] = G[k]
        ev[i] = zscore_map(-np.log(J[L] + 1e-30))
    return Result(native=nat, evidence=ev, has=has)


VARIANTS = {"F04_harmonic_music": run}
