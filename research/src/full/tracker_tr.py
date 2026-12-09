"""Iteration 7: faster response to heart-rate transitions and a better reliability flag, as changes of the v6 TAIL only
(the v6 evidence is unchanged).

v6 tail (src/bench/core.py tail/hmm): grid HMM over 40..200 BPM, per second the posterior is blurred with a Gaussian
(sigma 1.5 BPM at rest, 3 BPM moving) plus a 1% uniform floor, multiplied by exp(beta * evidence). After a stop or a
start the true HR moves 2-5 BPM/s, so the posterior trails it (R17: -3.7 BPM while HR rises, +5.7 BPM while it falls).

Transition mechanisms (any combination, all causal):
  cp   motion change-point: a 2 s RMS of the chest |a| 0.7-4 Hz signal (much faster than the 10 s motion level) is
       compared with its value cp_lag seconds earlier; a log-ratio above cp_thr opens a boost of cp_dur seconds
       during which sigma = max(sigma, cp_sig).
  sur  evidence surprise (IMM-like): s = E.max() - E[argmax of the predicted posterior]; when s > sur_thr for
       sur_n consecutive seconds, that second uses sigma sur_sig and uniform floor sur_mix.
Both are person-independent and need no labels.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d, uniform_filter1d

from src.bench import core as C

G = C.G
BASE = {**C.V4}
TR = dict(cp=False, cp_thr=0.7, cp_lag=3, cp_dur=15, cp_sig=6.0,
          sur=False, sur_thr=0.25, sur_n=2, sur_sig=6.0, sur_mix=0.05)


def fast_motion(c, starts):
    """2 s RMS of the chest motion band at the END of every 10 s window (causal), (nw,)."""
    low = np.nan_to_num(c["low"][:, :3].astype(float))
    m = np.sqrt(uniform_filter1d(low ** 2, 100, axis=0, origin=49).mean(1))       # trailing 2 s (100 samples @50 Hz)
    return m[np.minimum(starts + C.W - 1, len(m) - 1)]


def boost_from_cp(fm, p):
    nw = len(fm)
    b = np.zeros(nw, bool)
    if not p["cp"]:
        return b
    lf = np.log(fm + 0.05)
    until = -1
    for t in range(nw):
        if t >= p["cp_lag"] and abs(lf[t] - lf[t - p["cp_lag"]]) > p["cp_thr"]:
            until = t + p["cp_dur"]
        b[t] = t <= until
    return b


def hmm(E, moving, has, p, extra=None, boost=None):
    nw = len(E)
    a = np.exp(-0.5 * ((G - p["prior"][0]) / p["prior"][1]) ** 2); a /= a.sum()
    hr, conf, surp = np.zeros(nw), np.zeros(nw), np.zeros(nw)
    run = 0
    for t in range(nw):
        sig = p["sm"] if moving[t] else p["sr"]
        mix = p["mix"]
        if boost is not None and boost[t]:
            sig = max(sig, p["cp_sig"])
        if p["sur"] and has[t]:
            s = E[t].max() - E[t][int(np.argmax(a))]
            run = run + 1 if s > p["sur_thr"] else 0
            surp[t] = s
            if run >= p["sur_n"]:
                sig = max(sig, p["sur_sig"]); mix = max(mix, p["sur_mix"])
        b = gaussian_filter1d(a, sig, mode="constant")
        b = (1 - mix) * b / b.sum() + mix / len(G)
        L = np.exp(p["beta"] * (E[t] - E[t].max())) if has[t] else np.ones(len(G))
        if extra is not None:
            L = L * extra[t]
        a = b * L; a /= a.sum()
        i = int(np.argmax(a)); hr[t] = G[i]; conf[t] = a[np.abs(G - G[i]) <= 3].sum()
    return hr, conf, surp


def tail(F, has, mot, Mspec, fm, p=None):
    """v6 tail with the transition mechanisms. Returns hr, conf, D, extra features for the reliability rule."""
    p = {**BASE, **TR, **(p or {})}
    cad = G[np.argmax(Mspec, axis=1)]
    moving = mot > p["mot"]
    near = np.zeros_like(F, dtype=bool)
    for k in (0.5, 1.0, 2.0):
        near |= np.abs(G[None, :] - k * cad[:, None]) <= p["cad_tol"] * k * cad[:, None]
    E = F - p["cad_pen"] * near * moving[:, None]
    on = np.where(near, F, -np.inf).max(1); off = np.where(~near, F, -np.inf).max(1)
    D = np.clip(on, 0, None) / (np.clip(on, 0, None) + np.clip(off, 0, None) + 1e-9); D[~moving] = 0
    boost = boost_from_cp(fm, p)
    hr1, c1, _ = hmm(E, moving, has, p, None, boost)
    off_, acc, have = np.zeros(len(F)), 0.0, False
    for t in range(len(F)):
        off_[t] = acc if have else 0.0
        if c1[t] >= p["cconf"] and D[t] <= p["cdmax"] and moving[t]:
            r = hr1[t] - p["phr"]
            acc, have = (r, True) if not have else (acc + (r - acc) / p["tau"], True)
    mu = p["phr"] + off_
    L = np.exp(-0.5 * ((G[None, :] - mu[:, None]) / p["psd"]) ** 2) + p["pfloor"]
    L[D <= p["dpr"]] = 1.0
    hr, conf, surp = hmm(E, moving, has, p, L, boost)
    # features for reliability: evidence peak at the estimate, peak sharpness, raw argmax agreement
    i = np.clip(np.round(hr - G[0]).astype(int), 0, len(G) - 1)
    Ehr = E[np.arange(len(E)), i]
    raw = G[np.argmax(E, 1)]
    feats = dict(D=D, conf=conf, conf_a=c1, Ehr=Ehr, Emax=E.max(1), raw_agree=np.abs(raw - hr) <= 4,
                 ab_agree=np.abs(hr1 - hr) <= 3, moving=moving, boost=boost, surprise=surp)
    return hr, conf, D, feats
