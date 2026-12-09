"""Benchmark core: windows, ACF score, v4 tail (cadence penalty + dominance + self-calibrated constant prior + HMM),
evaluation. Every algorithm maps a feature cache to (F (nw, G), has (nw,)) on the bpm grid; the SAME tail is applied."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d

from src.evaluation import metrics as M

G = np.arange(40.0, 201.0, 1.0)
ENV_FS, W, HOP = 50, 500, 50
LAG1 = 60.0 / G * ENV_FS
DEV = ["R01", "R02", "R03", "R04", "R06", "R07", "R08", "R09"]
TEST = ["R05", "R10"]
DAY = {"S01": 1, "S02": 2, "S03": 3, "S04": 4, "S05": 5, "S06": 6, "S07": 6, "S08": 6, "S09": 7}


def win_starts(c, win=W):
    m = len(c["t"])
    return np.arange(0, m - W + 1, HOP) + (W - win)          # all window lengths END at the same times as W=500


def win_times(c):
    return c["t"][0] + (np.arange(0, len(c["t"]) - W + 1, HOP) + W) / ENV_FS


def prep(w):
    """fill NaN by median, cap 3x median, 1 s moving-average detrend. Returns (d, valid)."""
    valid = np.isnan(w).mean(axis=0) < 0.1
    med = np.nanmedian(w, axis=0, keepdims=True)
    med = np.where(np.isnan(med), 0, med)
    w = np.where(np.isnan(w), med, w)
    w = np.minimum(w, 3 * med + 1e-12)
    k = ENV_FS
    cs = np.cumsum(np.vstack([np.zeros((1, w.shape[1])), np.pad(w, ((k // 2, k - 1 - k // 2), (0, 0)), mode="symmetric")]), axis=0)
    return w - (cs[k:] - cs[:-k]) / k, valid


def acf(d):
    n = len(d)
    F = np.fft.rfft(d, 2 * n, axis=0)
    ac = np.fft.irfft(F * np.conj(F), axis=0)[:n] / (n - np.arange(n))[:, None]
    return ac / (ac[0:1] + 1e-20)


def at(ac, L):
    lags = np.arange(len(ac))
    return np.stack([np.interp(L, lags, ac[:, j], right=0.0) for j in range(ac.shape[1])])   # (C, G)


def acf_score(d, w2=0.5, wh=0.3):
    ac = acf(d)
    return (1 - w2) * at(ac, LAG1) + w2 * np.maximum(at(ac, 2 * LAG1), 0) - wh * np.maximum(at(ac, LAG1 / 2), 0)


def motion_feats(c):
    low = c["low"]
    mot, M_ = [], []
    nfft = 4096
    f = np.fft.rfftfreq(nfft, 1 / ENV_FS) * 60
    hann = np.hanning(W)
    for a in win_starts(c):
        lw = low[a:a + W]
        v = ~np.isnan(lw).any(axis=0)
        lw = np.nan_to_num(lw[:, v]) if v.any() else np.zeros((W, 1))
        lw = lw - lw.mean(axis=0)
        P = (np.abs(np.fft.rfft(lw * hann[:, None], nfft, axis=0)) ** 2).sum(axis=1)
        Ms = np.interp(G, f, P)
        M_.append(Ms / (Ms.max() + 1e-30)); mot.append(float(np.sqrt(np.mean(lw ** 2))))
    return np.array(mot), np.array(M_)


def channel_maps(c, keys, win=W, w2=0.5, wh=0.3):
    """mean ACF score over valid channels of the given cache keys -> F (nw,G), has, per-channel maps (nw,C,G)"""
    X = np.concatenate([c[k] for k in keys], axis=1)
    out, has, per = [], [], []
    for a in win_starts(c, win):
        d, v = prep(X[a:a + win])
        S = acf_score(d, w2, wh)
        per.append(np.where(v[:, None], S, np.nan))
        out.append(S[v].mean(axis=0) if v.any() else np.zeros(len(G))); has.append(v.any())
    return np.array(out), np.array(has), np.array(per)


V4 = dict(cad_pen=0.7, cad_tol=0.1, mot=0.3, beta=1.0, sr=1.5, sm=3.0, mix=0.01, prior=(90.0, 30.0),
          phr=110.0, psd=25.0, pfloor=0.05, dpr=0.7, tau=120.0, cconf=0.3, cdmax=0.5)


def hmm(E, moving, has, p, extra=None):
    nw = len(E)
    a = np.exp(-0.5 * ((G - p["prior"][0]) / p["prior"][1]) ** 2); a /= a.sum()
    hr, conf = np.zeros(nw), np.zeros(nw)
    for t in range(nw):
        b = gaussian_filter1d(a, p["sm"] if moving[t] else p["sr"], mode="constant")
        b = (1 - p["mix"]) * b / b.sum() + p["mix"] / len(G)
        L = np.exp(p["beta"] * (E[t] - E[t].max())) if has[t] else np.ones(len(G))
        if extra is not None:
            L = L * extra[t]
        a = b * L; a /= a.sum()
        i = int(np.argmax(a)); hr[t] = G[i]; conf[t] = a[np.abs(G - G[i]) <= 3].sum()
    return hr, conf


def tail(F, has, mot, Mspec, p=None, prior=True, emission=None):
    """v4 decision tail. emission (nw,G) optional extra likelihood (e.g. NN) multiplied in both trackers."""
    p = {**V4, **(p or {})}
    cad = G[np.argmax(Mspec, axis=1)]
    moving = mot > p["mot"]
    near = np.zeros_like(F, dtype=bool)
    for k in (0.5, 1.0, 2.0):
        near |= np.abs(G[None, :] - k * cad[:, None]) <= p["cad_tol"] * k * cad[:, None]
    E = F - p["cad_pen"] * near * moving[:, None]
    on = np.where(near, F, -np.inf).max(1); off = np.where(~near, F, -np.inf).max(1)
    D = np.clip(on, 0, None) / (np.clip(on, 0, None) + np.clip(off, 0, None) + 1e-9); D[~moving] = 0
    hr1, c1 = hmm(E, moving, has, p, emission)
    if not prior:
        return hr1, c1, D
    off_, acc, have = np.zeros(len(F)), 0.0, False
    for t in range(len(F)):
        off_[t] = acc if have else 0.0
        if c1[t] >= p["cconf"] and D[t] <= p["cdmax"] and moving[t]:
            r = hr1[t] - p["phr"]
            acc, have = (r, True) if not have else (acc + (r - acc) / p["tau"], True)
    mu = p["phr"] + off_
    L = np.exp(-0.5 * ((G[None, :] - mu[:, None]) / p["psd"]) ** 2) + p["pfloor"]
    L[D <= p["dpr"]] = 1.0
    if emission is not None:
        L = L * emission
    hr, conf = hmm(E, moving, has, p, L)
    return hr, conf, D


def frame(c, hr, conf, D=None):
    t = win_times(c)
    i = np.clip(np.round((t - 3.0 - c["t"][0]) * ENV_FS).astype(int), 0, len(c["t"]) - 1)
    j = np.clip(np.round((t - c["t"][0]) * ENV_FS).astype(int) - 1, 0, len(c["t"]) - 1)
    return pd.DataFrame(dict(seg_id=c["seg_id"], rec_id=c["rec_id"], session=c["session"], t=t, hr=hr, conf=conf,
                             ref=c["polar"][i].astype(float), activity=c["activity"][j],
                             D=np.nan if D is None else D))


ACTS = ("sitting", "standing", "walking", "marching", "walk_fast")


def score2(rep):
    r = rep.set_index("activity")["mae"]
    v = [r.get(a, np.nan) for a in ACTS]
    return float(0.5 * np.nanmean(v) + 0.5 * np.nanmax(v))


def summary(df, name):
    dev = df[df.rec_id.isin(DEV)]
    rep = M.report(dev, ("activity",))
    r = rep.set_index("activity")
    row = dict(algo=name, score2=round(score2(rep), 2))
    for a in ACTS + ("stand_sit",):
        row[a] = round(r.loc[a, "mae"], 2) if a in r.index else np.nan
    dv = dev.dropna(subset=["ref"])
    rel = dv[(dv.D.fillna(0) <= 0.6) & (dv.conf >= 0.3)]
    for a in ("sitting", "standing", "walking"):
        g = dv[dv.activity == a]; gr = rel[rel.activity == a]
        row[f"{a}_rel"] = f"{(gr.hr - gr.ref).abs().mean():.1f}@{len(gr) / max(len(g), 1):.0%}"
    for rec in TEST:
        g = df[(df.rec_id == rec)].dropna(subset=["ref"])
        row[f"TEST_{rec}"] = round((g.hr - g.ref).abs().mean(), 2)
    return row
