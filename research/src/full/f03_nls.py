"""Harmonic nonlinear least squares (NLS) pitch estimator with MAP model-order selection
(Christensen MG, Jakobsson A. Multi-Pitch Estimation. Morgan & Claypool 2009, ch. 2; Christensen, Hojvang, Jakobsson,
Jensen, 'Joint fundamental frequency and order estimation using optimal filtering', EURASIP 2011 - the MAP rule).
Multichannel extension: Jensen JR, Christensen MG, Jensen SH, 'Nonlinear least squares methods for joint DOA and pitch
estimation' / multi-channel harmonic model with independent noise per channel (log-likelihoods add).

Model per channel c: x_c(n) = sum_{l=1..L} a_{c,l} cos(l w0 n) + b_{c,l} sin(l w0 n) + e_c(n), real signals.
For each (w0, L): exact LS fit, residual variance s2_c(w0, L) = ||x_c - Z (Z'Z)^-1 Z' x_c||^2 / N   (no white-noise
approximation, the Gram matrix is inverted exactly).
Order selection (MAP, Djuric / Christensen): L* = argmin_L  sum_c N/2 ln s2_c(w0^(L), L) + (3/2) ln N + L ln N
  (2 real amplitudes per harmonic + frequency + noise variance per channel; we use the textbook form for real data).
Read-out: w0* = argmin over the joint (w0, L*) cost. Evidence on the grid: -cost(w0, L*) (log-likelihood).
Signal: chest 20-60 Hz z envelope (50 Hz), 10 s windows; L <= 6 and L f0 < 25 Hz.
"""
from __future__ import annotations

import numpy as np

from src.full.common import ENV_FS, G, Result, env_windows, zscore_map

SOURCE = "Christensen MG, Jakobsson A. Multi-Pitch Estimation, 2009 (NLS + MAP order selection)"
N, LMAX = 500, 6
n = np.arange(N) - (N - 1) / 2
W0 = 2 * np.pi * G / 60 / ENV_FS
Z = np.zeros((len(G), N, 2 * LMAX))
for l in range(1, LMAX + 1):
    Z[:, :, 2 * l - 2] = np.cos(l * np.outer(W0, n)); Z[:, :, 2 * l - 1] = np.sin(l * np.outer(W0, n))
LOK = np.array([[l * g / 60 < ENV_FS / 2 - 0.5 for l in range(1, LMAX + 1)] for g in G])
GINV = {}
for L in range(1, LMAX + 1):
    A = np.einsum("gni,gnj->gij", Z[:, :, :2 * L], Z[:, :, :2 * L])
    GINV[L] = np.linalg.inv(A + 1e-9 * np.eye(2 * L))


def costs(Xw, val):
    """Xw (C, N) windows (z-scored), val (C,) -> negative log-likelihood (L, G) summed over valid channels."""
    x = Xw[val]
    B = np.einsum("gnk,cn->cgk", Z, x)                         # (C, G, 2LMAX)
    e0 = (x ** 2).sum(1)                                        # (C,)
    J = np.full((LMAX, len(G)), np.inf)
    for L in range(1, LMAX + 1):
        b = B[:, :, :2 * L]
        proj = np.einsum("cgi,gij,cgj->cg", b, GINV[L], b)
        s2 = np.maximum(e0[:, None] - proj, 1e-6 * e0[:, None]) / N
        nll = (N / 2 * np.log(s2)).sum(0) + len(x) * (1.5 * np.log(N) + L * np.log(N))
        J[L - 1] = np.where(LOK[:, L - 1], nll, np.inf)
    return J


def run(ctx):
    Xw, val = env_windows(ctx)
    has = val.any(1)
    nat = np.full(ctx.nw, np.nan); ev = np.zeros((ctx.nw, len(G)))
    for i in np.flatnonzero(has):
        J = costs(Xw[i], val[i])
        Lb = np.argmin(J, axis=0)                               # best order per f0
        Jb = J[Lb, np.arange(len(G))]
        nat[i] = G[np.argmin(Jb)]
        ll = -(Jb - np.min(Jb))
        ev[i] = zscore_map(np.maximum(ll, -50))
    return Result(native=nat, evidence=ev, has=has)


VARIANTS = {"F03_nls_map": run}
