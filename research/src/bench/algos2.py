"""Iteration-4b: methods inspired by challenge winners / classic BCG work (all data-free).
B01 TROIKA/JOSS-style spectral peak tracking with verification (SP Cup 2015 family) on v5 evidence
B02 WFPV-style Wiener filtering of the envelope spectrum with a gait-noise reference (SP Cup 2015, Temko)
B03 SQI switching: per window use the single best-quality channel (CinC 2014 multimodal fusion idea)
B04 CLIE-style Bayesian fusion of ACF, AMDF and maximum-amplitude-pairs interval estimators (Brueser et al., BCG)
B05 SPECMAR-style spectral subtraction of the gait reference before the ACF
B06 late-fusion vote: median of trackers (v5, v4-c1, A27-noback, K6)
"""
from __future__ import annotations

import numpy as np

from src.bench import core as C, v5

G = C.G


def _zch(c):
    return np.concatenate([c["rms_b20"][:, :3], c["rms_b30"][:, :3]], axis=1)


# ---------------- B01: deterministic peak tracking with verification ----------------
def troika_track(E, has, mot, delta=8.0, verify=4):
    hr = np.full(len(E), np.nan)
    prev, pending, pend_n = None, None, 0
    for t in range(len(E)):
        if not has[t]:
            hr[t] = prev if prev is not None else np.nan
            continue
        e = E[t]
        pk = [i for i in range(1, len(G) - 1) if e[i] >= e[i - 1] and e[i] >= e[i + 1]]
        pk = sorted(pk, key=lambda i: -e[i])[:3]
        if prev is None:
            prev = G[pk[0]] if pk else 90.0
        else:
            near = [i for i in pk if abs(G[i] - prev) <= delta]
            if near:
                cand = G[max(near, key=lambda i: e[i])]
                prev = prev + np.clip(cand - prev, -3, 3)
                pending, pend_n = None, 0
            else:
                top = G[pk[0]]
                if pending is not None and abs(top - pending) <= 5:
                    pend_n += 1
                else:
                    pending, pend_n = top, 1
                if pend_n >= verify:              # verification: a consistent new peak -> jump
                    prev, pending, pend_n = top, None, 0
        hr[t] = prev
    return hr


# ---------------- envelope-spectrum helpers ----------------
def _wiener_acf(c, mode, alpha=1.0):
    X = _zch(c)
    cm = dict(c); cm["low"] = c["low"][:, :3]
    mot, Ms = C.motion_feats(cm)
    n = C.W
    f = np.fft.rfftfreq(2 * n, 1 / C.ENV_FS) * 60
    out, has = [], []
    for k, a in enumerate(C.win_starts(c)):
        d, v = C.prep(X[a:a + n])
        if not v.any():
            out.append(np.zeros(len(G))); has.append(False); continue
        F = np.fft.rfft(d, 2 * n, axis=0)
        P = np.abs(F) ** 2
        if mot[k] > 0.3:
            # gait noise model: the motion spectrum (and its harmonics up to 4x) mapped onto the envelope spectrum
            Nm = np.interp(f, G, Ms[k], left=0, right=0)
            for h in (2, 3, 4):
                Nm = np.maximum(Nm, np.interp(f / h, G, Ms[k], left=0, right=0) / h)
            Nm = Nm[:, None] * P.max(axis=0, keepdims=True)
            if mode == "wiener":
                Wg = P / (P + alpha * Nm + 1e-30)
            else:                                            # spectral subtraction (SPECMAR-like)
                Wg = np.maximum(P - alpha * Nm, 0.05 * P) / (P + 1e-30)
            P = P * Wg
        ac = np.fft.irfft(P, axis=0)[:n] / (n - np.arange(n))[:, None]
        ac = ac / (ac[0:1] + 1e-20)
        S = 0.5 * C.at(ac, C.LAG1) + 0.5 * np.maximum(C.at(ac, 2 * C.LAG1), 0) - 0.3 * np.maximum(C.at(ac, C.LAG1 / 2), 0)
        out.append(S[v].mean(0)); has.append(True)
    return np.array(out), np.array(has), (mot, Ms)


def wiener(c):
    F, has, motv = _wiener_acf(c, "wiener")
    F1 = C.channel_maps(c, ["mf"])[0]
    return 0.7 * F + 0.3 * F1, has, motv


def specsub(c):
    F, has, motv = _wiener_acf(c, "sub")
    F1 = C.channel_maps(c, ["mf"])[0]
    return 0.7 * F + 0.3 * F1, has, motv


# ---------------- B03 SQI switching ----------------
def sqi_switch(c):
    cm = dict(c); cm["low"] = c["low"][:, :3]
    mot, Ms = C.motion_feats(cm)
    cc = dict(c); cc["_x"] = np.concatenate([_zch(c), c["mf"]], axis=1)
    _, has, per = C.channel_maps(cc, ["_x"])
    cad = G[np.argmax(Ms, 1)]
    near = np.zeros((len(per), len(G)), bool)
    for k in (0.5, 1, 2):
        near |= np.abs(G[None] - k * cad[:, None]) <= 0.1 * k * cad[:, None]
    near &= (mot > 0.3)[:, None]
    q = np.where(near[:, None, :], -np.inf, np.nan_to_num(per, nan=-np.inf)).max(2)
    best = np.argmax(q, axis=1)
    F = np.nan_to_num(per[np.arange(len(per)), best])
    return F, has, (mot, Ms)


# ---------------- B04 CLIE-style Bayesian fusion of 3 interval estimators ----------------
def clie(c):
    cm = dict(c); cm["low"] = c["low"][:, :3]
    mot, Ms = C.motion_feats(cm)
    X = np.concatenate([_zch(c), c["mf"]], axis=1)
    lags = np.round(C.LAG1).astype(int)
    out, has = [], []
    for a in C.win_starts(c):
        d, v = C.prep(X[a:a + C.W])
        if not v.any():
            out.append(np.zeros(len(G))); has.append(False); continue
        d = d[:, v]
        ac = C.acf(d)
        s_acf = C.at(ac, C.LAG1)                                     # (C,G)
        logp = np.zeros(len(G))
        for j in range(d.shape[1]):
            x = d[:, j]
            amdf = np.array([np.mean(np.abs(x[L:] - x[:-L])) for L in lags])
            mapr = np.array([np.max(x[L:] + x[:-L]) for L in lags])
            p1 = np.exp(4 * s_acf[j]); p1 /= p1.sum()
            p2 = np.exp(-4 * amdf / (amdf.mean() + 1e-12)); p2 /= p2.sum()
            p3 = np.exp(4 * mapr / (mapr.max() + 1e-12)); p3 /= p3.sum()
            logp += np.log(p1 * p2 * p3 + 1e-12)
        logp /= d.shape[1]
        out.append(logp - logp.max()); has.append(True)
    F = np.array(out)
    F = F / (np.nanstd(F) + 1e-12) * 0.15
    return F, np.array(has), (mot, Ms)


# ---------------- runners returning frames ----------------
def run_map(c, fn):
    F, has, motv = fn(c)
    hr, conf, D = C.tail(F, has, *motv)
    return C.frame(c, np.where(has, hr, np.nan), conf, D)


def run_troika(c):
    F, has, mot = v5.evidence(c)
    hr_h, conf, D = C.tail(F, has, *mot)
    cad = G[np.argmax(mot[1], 1)]
    moving = mot[0] > 0.3
    near = np.zeros_like(F, bool)
    for k in (0.5, 1, 2):
        near |= np.abs(G[None] - k * cad[:, None]) <= 0.1 * k * cad[:, None]
    E = F - 0.7 * near * moving[:, None]
    hr = troika_track(E, has, mot[0])
    return C.frame(c, hr, conf, D)


def run_vote(c, others):
    """median of HR tracks of several estimators (others: list of frames for the same segment)."""
    H = np.array([o.hr.to_numpy() for o in others])
    df = others[0].copy()
    df["hr"] = np.nanmedian(H, axis=0)
    spread = np.nanmax(H, 0) - np.nanmin(H, 0)
    df["conf"] = np.where(spread <= 5, df.conf, df.conf * 0.5)    # disagreement lowers confidence
    return df


# ---------------- B03 variants ----------------
def sqi_switch_k(c, k=1, pool="z+mf", weight=False):
    cm = dict(c); cm["low"] = c["low"][:, :3]
    mot, Ms = C.motion_feats(cm)
    parts = {"z+mf": [_zch(c), c["mf"]], "z": [_zch(c)], "z+mf+fb": [_zch(c), c["mf"], c["fb"]],
             "z4+mf": [c["rms_b20"], c["rms_b30"], c["mf"]]}[pool]
    cc = dict(c); cc["_x"] = np.concatenate(parts, axis=1)
    _, has, per = C.channel_maps(cc, ["_x"])
    cad = G[np.argmax(Ms, 1)]
    near = np.zeros((len(per), len(G)), bool)
    for m in (0.5, 1, 2):
        near |= np.abs(G[None] - m * cad[:, None]) <= 0.1 * m * cad[:, None]
    near &= (mot > 0.3)[:, None]
    q = np.where(near[:, None, :], -np.inf, np.nan_to_num(per, nan=-np.inf)).max(2)
    order = np.argsort(-q, axis=1)[:, :k]
    sel = np.take_along_axis(np.nan_to_num(per), order[:, :, None], axis=1)        # (nw,k,G)
    if weight:
        w = np.maximum(np.take_along_axis(q, order, axis=1), 0) ** 2
        F = (sel * w[..., None]).sum(1) / np.maximum(w.sum(1, keepdims=True), 1e-9)
    else:
        F = sel.mean(1)
    return F, has, (mot, Ms)


def sqi_switch_q(c, pool, quality="peak"):
    """quality: 'peak' (B03), 'prominence' (B07: (max-median)/std off-cadence), 'agree' (B08: number of channels whose
    off-cadence argmax lies within +-4 bpm of this channel's argmax; ties -> peak)."""
    cm = dict(c); cm["low"] = c["low"][:, :3]
    mot, Ms = C.motion_feats(cm)
    parts = {"z+mf": [_zch(c), c["mf"]], "z+mf+fb": [_zch(c), c["mf"], c["fb"]]}[pool]
    cc = dict(c); cc["_x"] = np.concatenate(parts, axis=1)
    _, has, per = C.channel_maps(cc, ["_x"])
    cad = G[np.argmax(Ms, 1)]
    near = np.zeros((len(per), len(G)), bool)
    for m in (0.5, 1, 2):
        near |= np.abs(G[None] - m * cad[:, None]) <= 0.1 * m * cad[:, None]
    near &= (mot > 0.3)[:, None]
    P = np.where(near[:, None, :], -np.inf, np.nan_to_num(per, nan=-np.inf))
    peak = P.max(2)
    if quality == "peak":
        q = peak
    elif quality == "prominence":
        Pf = np.where(np.isfinite(P), P, np.nan)
        q = (peak - np.nanmedian(Pf, 2)) / (np.nanstd(Pf, 2) + 1e-9)
        q = np.where(np.isfinite(peak), q, -np.inf)
    else:
        am = G[np.argmax(P, 2)]
        valid = np.isfinite(peak)
        agree = (np.abs(am[:, :, None] - am[:, None, :]) <= 4) & valid[:, None, :] & valid[:, :, None]
        q = np.where(valid, agree.sum(2) + 0.1 * np.maximum(peak, 0), -np.inf)
    best = np.argmax(q, 1)
    return np.nan_to_num(per[np.arange(len(per)), best]), has, (mot, Ms)


def v6_q(c, quality):
    Fm, hm, motv = sqi_switch_q(c, "z+mf", quality)
    Fr, hr_, _ = sqi_switch_q(c, "z+mf+fb", quality)
    mv = (motv[0] > 0.3)[:, None]
    return np.where(mv, Fm, Fr), hm | hr_, motv
