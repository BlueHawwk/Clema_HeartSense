"""Regularized M-FOCUSS (Cotter, Rao, Engan, Kreutz-Delgado, IEEE TSP 2005), used by TROIKA (single vector) and JOSS
(multiple measurement vectors).

  min ||Y - Phi X||_F^2 + lam * sum_i ||X[i,:]||_2^p ,  0 < p <= 1
  iteration: W = diag(c_i^(1 - p/2)), c_i = ||X[i,:]||_2 ;  A = Phi W ;  X = W A^H (A A^H + lam I)^-1 Y
  initialisation: minimum-norm solution (W = I).
"""
from __future__ import annotations

import numpy as np


def m_focuss(Phi, Y, p=0.8, lam=0.1, iters=5, prune=1e-10):
    Y = Y if Y.ndim == 2 else Y[:, None]
    M = Phi.shape[0]
    I = np.eye(M)
    A = Phi
    X = A.conj().T @ np.linalg.solve(A @ A.conj().T + lam * I, Y)
    for _ in range(iters):
        c = np.sqrt((np.abs(X) ** 2).sum(axis=1))
        w = c ** (1 - p / 2)
        keep = w > prune * (w.max() + 1e-300)
        A = Phi[:, keep] * w[keep][None, :]
        Q = A.conj().T @ np.linalg.solve(A @ A.conj().T + lam * I, Y)
        X = np.zeros_like(X)
        X[keep] = w[keep][:, None] * Q
    return X


def fourier_dictionary(M, N, cols=None):
    """Phi[m, n] = exp(j 2 pi m n / N), m = 0..M-1; optionally only the given column indices n."""
    n = np.arange(N) if cols is None else np.asarray(cols)
    return np.exp(2j * np.pi * np.outer(np.arange(M), n) / N)
