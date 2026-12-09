"""H20: physiological prior from accelerometer intensity (NOT a measurement of HR).
HR_ss = ridge(causal EMA features of motion level and cadence) learned on training sessions only.
Used as an extra likelihood N(grid; HR_ss, s_p) inside the HMM, only when moving (motion > gate)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from src.methods import spectral_tracker as ST

TAUS = (15, 30, 60, 120, 300)


def ema(x, tau):
    a = 1.0 / tau
    y = np.empty_like(x, dtype=float)
    acc = x[0]
    for i, v in enumerate(x):
        acc += a * (v - acc)
        y[i] = acc
    return y


def features(pre):
    mot = pre["motion"]
    cad = ST.GRID[np.argmax(pre["M"], 1)] * (mot > 0.3)
    d = dict(m=mot, logm=np.log(mot + 0.02), cad=cad)
    for tau in TAUS:
        e = ema(mot, tau)
        d[f"m{tau}"], d[f"lm{tau}"], d[f"c{tau}"] = e, np.log(e + 0.02), ema(cad, tau)
    return pd.DataFrame(d)


FEATS = ["m", "logm", "cad"] + [f"{k}{t}" for t in TAUS for k in ("m", "lm", "c")]


def fit(pres, refs):
    X = pd.concat([features(p) for p in pres], ignore_index=True)
    y = np.concatenate(refs)
    ok = np.isfinite(y)
    return Ridge(1.0).fit(X[FEATS][ok], y[ok])


def extra_likelihood(model, pre, s_p=15.0, gate=0.3, floor=0.05):
    hss = model.predict(features(pre)[FEATS])
    L = np.exp(-0.5 * ((ST.GRID[None, :] - hss[:, None]) / s_p) ** 2) + floor
    L[pre["motion"] <= gate] = 1.0
    return L, hss


def cadence_dominance(pre, params, tol=0.1, mults=(0.5, 1.0, 2.0)):
    """D in [0,1]: share of the fused ACF-score peak explained by gait harmonics (before the cadence penalty).
    D ~ 1 -> the strongest periodicity is the gait itself -> SCG evidence unreliable."""
    q = {**ST.DEFAULT, **params}
    F, _ = ST.fuse_acf(pre, q)
    cad = ST.GRID[np.argmax(pre["M"], axis=1)]
    near = np.zeros_like(F, dtype=bool)
    for k in mults:
        near |= np.abs(ST.GRID[None, :] - k * cad[:, None]) <= tol * k * cad[:, None]
    top = F.max(axis=1)
    on = np.where(near, F, -np.inf).max(axis=1)
    off = np.where(~near, F, -np.inf).max(axis=1)
    D = np.clip(on, 0, None) / (np.clip(on, 0, None) + np.clip(off, 0, None) + 1e-9)
    D[pre["motion"] <= 0.3] = 0.0
    return D


def extra_likelihood_dom(model, pre, params, s_p=20.0, d_thr=0.55, floor=0.05):
    hss = model.predict(features(pre)[FEATS])
    D = cadence_dominance(pre, params)
    L = np.exp(-0.5 * ((ST.GRID[None, :] - hss[:, None]) / s_p) ** 2) + floor
    L[D <= d_thr] = 1.0
    return L, hss, D


def personal_offset(hr1, conf1, D, motion, hss, tau=120.0, conf_min=0.3, d_max=0.5, mot_min=0.3):
    """H21 causal self-calibration: EMA of (SCG-measured HR - population HR_ss) over past RELIABLE moving windows.
    Value at t uses windows < t only. 0 until the first reliable window."""
    off = np.zeros(len(hr1))
    acc, have = 0.0, False
    a = 1.0 / tau
    for t in range(len(hr1)):
        off[t] = acc if have else 0.0
        if np.isfinite(hr1[t]) and conf1[t] >= conf_min and D[t] <= d_max and motion[t] > mot_min:
            r = hr1[t] - hss[t]
            if not have:
                acc, have = r, True
            else:
                acc += a * (r - acc)
    return off


def estimate_v3(pre, params, model, s_p=25.0, d_thr=0.7, floor=0.05, calibrate=True):
    """v1 tracker (pass 1, no prior) -> personal offset -> pass 2 with personalised, dominance-gated prior."""
    t, hr1, conf1 = ST.estimate(pre, params)
    hss = model.predict(features(pre)[FEATS])
    D = cadence_dominance(pre, params)
    off = personal_offset(hr1, conf1, D, pre["motion"], hss) if calibrate else 0.0
    mu = hss + off
    L = np.exp(-0.5 * ((ST.GRID[None, :] - mu[:, None]) / s_p) ** 2) + floor
    act = D > d_thr
    L[~act] = 1.0
    t, hr, conf = ST.estimate(pre, params, L)
    return t, hr, conf, np.where(act, "activity", "scg"), mu
