"""Independent component analysis of the chest envelope channels (FastICA: Hyvarinen A, Oja E. Independent component
analysis: algorithms and applications. Neural Networks 13, 2000). Catalogue #30 (PCA was tested as A07; ICA was not).
Per 10 s window: the 3 chest z envelopes + 3 x/y-envelope channels of the 20-60 Hz band ('xy' cache, chest sensors) are
whitened and separated (FastICA, logcosh, 6 components, max 200 iterations). The cardiac component is the one with
the highest v6-style ACF periodicity score in 40-200 bpm excluding cadence harmonics while moving (blind selection,
no labels). Evidence = its ACF score (tail); native = its argmax.
"""
from __future__ import annotations

import warnings

import numpy as np
from sklearn.decomposition import FastICA

from src.bench import core as C
from src.full.common import G, Result

SOURCE = "Hyvarinen & Oja 2000 (FastICA)"


def run(ctx):
    X = np.concatenate([ctx.c["rms_b20"][:, :3], ctx.c["xy"][:, :6]], 1).astype(float)
    near = ctx.near_cadence()
    F = np.zeros((ctx.nw, len(G))); has = np.zeros(ctx.nw, bool); nat = np.full(ctx.nw, np.nan)
    for i in range(ctx.nw):
        a = ctx.starts[i]
        d, v = C.prep(X[a:a + C.W])
        if v.sum() < 2:
            continue
        Z = d[:, v]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            S = FastICA(n_components=Z.shape[1], whiten="unit-variance", max_iter=200, random_state=0).fit_transform(Z)
        sc = C.acf_score(S)                                   # sign-invariant (ACF)
        best = np.max(np.where(near[i][None], -np.inf, sc), 1)
        k = int(np.argmax(best))
        F[i] = sc[k]; has[i] = True; nat[i] = G[np.argmax(np.where(near[i], -np.inf, sc[k]))]
    return Result(native=nat, evidence=F, has=has)


VARIANTS = {"F30_fastica": run}
