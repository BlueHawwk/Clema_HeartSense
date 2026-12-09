"""H12: learning-to-rank HR candidates (DSP proposes, small GBM disposes) + the same HMM tracker.

Per window: candidates = top-K local maxima of the fused ACF score. Features describe each candidate (score, rank,
harmonic consistency, distance to cadence harmonics, motion level ...). A HistGradientBoostingClassifier predicts
P(candidate within +-5 bpm of HR). Emission over the grid = sum_i p_i * N(grid; cand_i, 3 bpm) + floor.
Training uses Polar only on training sessions (LOSO), inputs are accelerometer-derived only.
Deployability: <=100 trees of depth <=4 -> a few kB on an MCU.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.signal import argrelmax
from sklearn.ensemble import HistGradientBoostingClassifier

from src.methods import spectral_tracker as ST

G = ST.GRID
K = 8


def curves(pre, p):
    q = {**ST.DEFAULT, **p}
    F1, has = ST.fuse_acf(pre, {**q, "w2": 0.0, "wh": 0.0})
    F2, _ = ST.fuse_acf(pre, {**q, "w2": 1.0, "wh": 0.0})
    FH, _ = ST.fuse_acf(pre, {**q, "w2": 0.0, "wh": 1.0})
    return F1, F2, F1 - FH, has


def candidates(pre, p, ref=None):
    F1, F2, AH, has = curves(pre, p)
    cad = G[np.argmax(pre["M"], axis=1)]
    mstr = pre["M"].max(axis=1) / (pre["M"].mean(axis=1) + 1e-9)
    rows = []
    for t in range(len(F1)):
        if not has[t]:
            continue
        f = F1[t]
        pk = argrelmax(np.concatenate([[-9], f, [-9]]))[0] - 1
        pk = pk[(pk >= 0) & (pk < len(G))]
        pk = pk[np.argsort(-f[pk])][:K]
        fmax = f[pk].max() if len(pk) else 1
        for r, i in enumerate(pk):
            c = G[i]
            dc = min(abs(c - k * cad[t]) / (k * cad[t]) for k in (0.5, 1.0, 2.0))
            rows.append(dict(w=t, cand=c, score=f[i], rank=r, rel=f[i] - fmax, a2=F2[t, i], ah=AH[t, i],
                             a2_at_half=np.interp(c / 2, G, F1[t], left=0), dcad=dc, cad=cad[t], mstr=mstr[t],
                             motion=pre["motion"][t], n_peaks=len(pk),
                             label=np.nan if ref is None or not np.isfinite(ref[t]) else float(abs(c - ref[t]) <= 5)))
    return pd.DataFrame(rows)


FEATS = ["cand", "score", "rank", "rel", "a2", "ah", "a2_at_half", "dcad", "cad", "mstr", "motion", "n_peaks"]


def fit(df):
    d = df.dropna(subset=["label"])
    m = HistGradientBoostingClassifier(max_iter=100, max_depth=4, learning_rate=0.08, l2_regularization=1.0,
                                       random_state=0)
    m.fit(d[FEATS], d["label"].astype(int))
    return m


def emission(model, cand_df, nw, floor=0.02, width=3.0):
    E = np.full((nw, len(G)), floor)
    if len(cand_df):
        pr = model.predict_proba(cand_df[FEATS])[:, 1]
        for (w, c), pv in zip(cand_df[["w", "cand"]].to_numpy(), pr):
            E[int(w)] += pv * np.exp(-0.5 * ((G - c) / width) ** 2)
    return E


def estimate(pre, model, p, cand_df=None):
    q = {**ST.DEFAULT, **p}
    if cand_df is None:
        cand_df = candidates(pre, q)
    E = emission(model, cand_df, len(pre["t"]))
    has = np.zeros(len(pre["t"]), bool)
    has[cand_df["w"].unique().astype(int)] = True
    tq = {**q, "emission": "pow", "beta": q.get("ml_beta", 1.0)}
    hr, conf = ST.track(np.log(E) - np.log(E).min(axis=1, keepdims=True) + 1e-6 if False else E, pre["motion"], tq, has)
    hr = np.where(has, hr, np.nan)
    hr = np.where(conf >= q["conf_min"], hr, np.nan)
    return pre["t"], hr, conf
