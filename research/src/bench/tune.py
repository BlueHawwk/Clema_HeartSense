"""Iteration 5: parameter optimisation of the SQI-switching family (v6 / H2 / B03) - no neural networks.

Precompute (once per segment and window length): per-channel ACF components A1=ac(T), A2=ac(2T), AH=ac(T/2) on the
bpm grid for 31 channels: z RMS 20-60 (c1,c2,dev) | z RMS 30-80 (c1,c2,dev) | matched filter | filterbank 8x3.
Everything else (scores, SQI selection, tail) is cheap and parametrised.
"""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d, uniform_filter1d

from src.bench import core as C

G = C.G
LAB = Path(__file__).resolve().parents[2]
PRE = LAB / "data/processed/tune"
WINS = (400, 500, 600)
# channel index groups inside the 31-channel stack
Z20, Z30, MF = [0, 1, 2], [3, 4, 5], [6]
FB = list(range(7, 31))                                   # band-major: band b, sensor s -> 7 + 3b + s
POOLS = {"z+mf": Z20 + Z30 + MF, "z": Z20 + Z30, "z+mf+fb": Z20 + Z30 + MF + FB, "fb": FB, "fb+mf": FB + MF,
         "z20+mf": Z20 + MF, "c1": [0, 3], "c1+mf": [0, 3, 6]}


def stack(c):
    return np.concatenate([c["rms_b20"][:, :3], c["rms_b30"][:, :3], c["mf"], c["fb"]], axis=1)


def precompute(c, cap=3.0):
    X = stack(c)
    out = {}
    for win in WINS:
        A1, A2, AH, VAL = [], [], [], []
        for a in C.win_starts(c, win):
            if a < 0:
                A1.append(np.zeros((31, len(G)), np.float16)); A2.append(A1[-1]); AH.append(A1[-1]); VAL.append(np.zeros(31, bool)); continue
            w = X[a:a + win]
            valid = np.isnan(w).mean(0) < 0.1
            med = np.nan_to_num(np.nanmedian(w, axis=0, keepdims=True))
            w = np.where(np.isnan(w), med, w)
            w = np.minimum(w, cap * med + 1e-12)
            k = C.ENV_FS
            cs = np.cumsum(np.vstack([np.zeros((1, 31)), np.pad(w, ((k // 2, k - 1 - k // 2), (0, 0)), mode="symmetric")]), axis=0)
            d = w - (cs[k:] - cs[:-k]) / k
            ac = C.acf(d)
            A1.append(C.at(ac, C.LAG1).astype(np.float16)); A2.append(C.at(ac, 2 * C.LAG1).astype(np.float16))
            AH.append(C.at(ac, C.LAG1 / 2).astype(np.float16)); VAL.append(valid)
        cm = dict(c); cm["low"] = c["low"][:, :3]
        mot, Ms = C.motion_feats(cm)
        out[win] = dict(A1=np.array(A1), A2=np.array(A2), AH=np.array(AH), valid=np.array(VAL), mot=mot, Ms=Ms.astype(np.float32))
    t = C.win_times(c)
    i = np.clip(np.round((t - 3.0 - c["t"][0]) * 50).astype(int), 0, len(c["t"]) - 1)
    j = np.clip(np.round((t - c["t"][0]) * 50).astype(int) - 1, 0, len(c["t"]) - 1)
    out["meta"] = dict(seg_id=c["seg_id"], rec_id=c["rec_id"], session=c["session"], t=t, ref=c["polar"][i].astype(float),
                       activity=c["activity"][j])
    return out


def load_all():
    return [pickle.load(open(p, "rb")) for p in sorted(PRE.glob("*.pkl"))]


DEFAULT = dict(
    win_rest=500, win_move=500, pool_rest="z+mf+fb", pool_move="z+mf", k_rest=1, k_move=1, w2=0.5, wh=0.3,
    q_excl=1, q_smooth=0, g_rm=0.3, beta_q=0.0,
    cad_pen=0.7, cad_tol=0.1, mot=0.3, beta=1.0, sr=1.5, sm=3.0, mix=0.01, prior=(90.0, 30.0),
    phr=110.0, psd=25.0, pfloor=0.05, dpr=0.7, tau=120.0, cconf=0.3, cdmax=0.5, use_prior=1,
    rel_d=0.6, rel_c=0.35,
)


def _near(Ms, mot, tol, gate):
    cad = G[np.argmax(Ms, axis=1)]
    near = np.zeros((len(cad), len(G)), bool)
    for k in (0.5, 1.0, 2.0):
        near |= np.abs(G[None, :] - k * cad[:, None]) <= tol * k * cad[:, None]
    return near & (mot > gate)[:, None]


def _select(P, win, pool, k, p, near):
    A1 = P[win]["A1"][:, pool].astype(np.float32); A2 = P[win]["A2"][:, pool].astype(np.float32)
    AH = P[win]["AH"][:, pool].astype(np.float32); val = P[win]["valid"][:, pool]
    S = (1 - p["w2"]) * A1 + p["w2"] * np.maximum(A2, 0) - p["wh"] * np.maximum(AH, 0)      # (nw, C, G)
    Sq = np.where(near[:, None, :], -np.inf, S) if p["q_excl"] else S
    q = np.where(val, Sq.max(2), -np.inf)
    if p["q_smooth"]:
        qf = np.where(np.isfinite(q), q, np.nan)
        qs = uniform_filter1d(np.nan_to_num(qf, nan=-1.0), int(p["q_smooth"]), axis=0, mode="nearest")
        q = np.where(np.isfinite(q), qs, -np.inf)
    order = np.argsort(-q, axis=1)[:, :k]
    F = np.take_along_axis(S, order[:, :, None], axis=1).mean(1)
    qbest = np.take_along_axis(q, order[:, :1], axis=1)[:, 0]
    return F, val.any(1), qbest


def evidence(P, p):
    """returns F (nw,G), has, motion, Ms, qbest"""
    mot, Ms = P[500]["mot"], P[500]["Ms"]
    near = _near(Ms, mot, p["cad_tol"], p["mot"])
    Fr, hr_, qr = _select(P, p["win_rest"], POOLS[p["pool_rest"]], p["k_rest"], p, near)
    Fm, hm, qm = _select(P, p["win_move"], POOLS[p["pool_move"]], p["k_move"], p, near)
    mv = (mot > p["g_rm"])[:, None]
    return np.where(mv, Fm, Fr), hr_ | hm, mot, Ms, np.where(mv[:, 0], qm, qr)


def hmm(E, moving, has, p, extra=None, beta_t=None):
    nw = len(E)
    a = np.exp(-0.5 * ((G - p["prior"][0]) / p["prior"][1]) ** 2); a /= a.sum()
    hr, conf = np.zeros(nw), np.zeros(nw)
    for t in range(nw):
        b = gaussian_filter1d(a, p["sm"] if moving[t] else p["sr"], mode="constant")
        b = (1 - p["mix"]) * b / b.sum() + p["mix"] / len(G)
        bt = p["beta"] if beta_t is None else beta_t[t]
        L = np.exp(bt * (E[t] - E[t].max())) if has[t] else np.ones(len(G))
        if extra is not None:
            L = L * extra[t]
        a = b * L; a /= a.sum()
        i = int(np.argmax(a)); hr[t] = G[i]; conf[t] = a[np.abs(G - G[i]) <= 3].sum()
    return hr, conf


def run(P, p):
    F, has, mot, Ms, q = evidence(P, p)
    near = _near(Ms, mot, p["cad_tol"], p["mot"])
    moving = mot > p["mot"]
    E = F - p["cad_pen"] * near
    on = np.where(near, F, -np.inf).max(1); off = np.where(~near, F, -np.inf).max(1)
    D = np.clip(on, 0, None) / (np.clip(on, 0, None) + np.clip(off, 0, None) + 1e-9); D[~moving] = 0
    beta_t = None
    if p["beta_q"]:
        beta_t = p["beta"] * (1 + p["beta_q"] * np.clip(np.nan_to_num(q, neginf=0), 0, 1))
    hr1, c1 = hmm(E, moving, has, p, None, beta_t)
    if not p["use_prior"]:
        hr, conf = hr1, c1
    else:
        off_, acc, have = np.zeros(len(F)), 0.0, False
        for t in range(len(F)):
            off_[t] = acc if have else 0.0
            if c1[t] >= p["cconf"] and D[t] <= p["cdmax"] and moving[t]:
                r = hr1[t] - p["phr"]
                acc, have = (r, True) if not have else (acc + (r - acc) / p["tau"], True)
        mu = p["phr"] + off_
        L = np.exp(-0.5 * ((G[None, :] - mu[:, None]) / p["psd"]) ** 2) + p["pfloor"]
        L[D <= p["dpr"]] = 1.0
        hr, conf = hmm(E, moving, has, p, L, beta_t)
    m = P["meta"]
    return dict(seg_id=m["seg_id"], rec_id=m["rec_id"], session=m["session"], t=m["t"], ref=m["ref"], activity=m["activity"],
                hr=np.where(has, hr, np.nan), conf=conf, D=D)
