"""Iteration 6b: can the back sensor improve v6? Five ways of using it, each as a minimal change of v6 (H3).

The back sensor works in R01-R07 (R04, R06: ~15% dropouts) and in all of R11-R17; it is missing in R08 (89%),
R09 and R10 (100%). Wherever the back is missing, every variant falls back to plain v6.

Back channels (50 Hz RMS envelopes, causal band-pass as in the cache): z 20-60, z 30-80, x 20-60, y 20-60 (cache) and
z in the 8 filterbank bands (computed here, same filters as the chest filterbank).

  K1a  back z 20-60 / 30-80 added to the SQI pools (moving and rest)            - back as one more cardiac channel
  K1b  K1a + back x, y and the 8 back filterbank channels (rest pool)
  K2   extra step-rhythm penalty at 0.5x/1x/2x of the BACK cadence when it differs from the chest cadence
  K3   discriminator while moving: E = F_v6 - lam * max(F_back, 0), F_back = mean ACF score of the back channels.
       Rationale: the heartbeat is much weaker on the back than on the chest, so a periodicity that is strong on the
       back is more likely gait than heart. lam in {0.25, 0.5, 1.0}
  K4   envelope-domain cancellation while moving: every chest channel of the moving pool is regressed (ridge, per
       10 s window) on the back envelopes (z/x/y 20-60, z 30-80, lags -2..+2 samples) and the residual is scored.
       (E43 found raw-band cancellation useless; gait impacts may be coherent in the envelope domain.)
A sixth use (back confirmation of the chest estimate as a reliability check) is evaluated in
experiments/runners/back_sensor_study.py, because it changes the 'reliable' flag rather than the estimate.
"""
from __future__ import annotations

import warnings

import numpy as np

from src.bench import core as C
from src.bench.features import FB, _band, envs
from src.full.common import G, Result

MOT = 0.3


def _maps(ctx, X):
    """per-channel ACF score maps (nw, C, G), NaN where the channel is invalid in the window."""
    per = []
    for a in ctx.starts:
        d, v = C.prep(X[a:a + C.W])
        S = C.acf_score(d)
        per.append(np.where(v[:, None], S, np.nan))
    return np.array(per)


def _near(cad, moving):
    near = np.zeros((len(cad), len(G)), bool)
    for m in (0.5, 1, 2):
        near |= np.abs(G[None] - m * cad[:, None]) <= 0.1 * m * cad[:, None]
    return near & moving[:, None]


def _sqi(per, near):
    """CinC-style switching: the single channel with the highest score away from the cadence harmonics."""
    q = np.where(near[:, None, :], -np.inf, np.nan_to_num(per, nan=-np.inf)).max(2)
    b = np.argmax(q, 1)
    F = np.nan_to_num(per[np.arange(len(per)), b])
    has = np.isfinite(per).all(2).any(1)
    return F, has


def _back(ctx):
    if "back" in ctx.cache:
        return ctx.cache["back"]
    c = ctx.c
    z = ctx.seg.acc[:, 3:4, 2]
    fb = np.concatenate([envs(_band(z, lo, hi))["rms"] for lo, hi in FB], axis=1)[:len(c["t"])]
    B = dict(zb=np.stack([c["rms_b20"][:, 3], c["rms_b30"][:, 3]], 1),
             xy=np.stack([c["xy"][:, 3], c["xy"][:, 7]], 1), fb=fb)
    ctx.cache["back"] = B
    return B


def _chest(ctx):
    if "chest" not in ctx.cache:
        c = ctx.c
        mv = np.concatenate([c["rms_b20"][:, :3], c["rms_b30"][:, :3], c["mf"]], 1)       # 7 moving-pool channels
        ctx.cache["chest"] = (mv, np.concatenate([mv, c["fb"]], 1))                     # + 24 -> rest pool
    return ctx.cache["chest"]


def _pools(ctx, extra_move=None, extra_rest=None):
    mv, rs = _chest(ctx)
    if extra_move is not None:
        mv = np.concatenate([mv, extra_move], 1)
    if extra_rest is not None:
        rs = np.concatenate([rs, extra_rest], 1)
    near = _near(ctx.cad, ctx.moving)
    Fm, hm = _sqi(_maps(ctx, mv), near)
    Fr, hr_ = _sqi(_maps(ctx, rs), near)
    return np.where(ctx.moving[:, None], Fm, Fr), hm | hr_


def v6_local(ctx):
    F, has = _pools(ctx)
    return Result(native=None, evidence=F, has=has)


def k1a(ctx):
    B = _back(ctx)
    F, has = _pools(ctx, B["zb"], B["zb"])
    return Result(native=None, evidence=F, has=has)


def k1b(ctx):
    B = _back(ctx)
    F, has = _pools(ctx, np.concatenate([B["zb"], B["xy"]], 1), np.concatenate([B["zb"], B["xy"], B["fb"]], 1))
    return Result(native=None, evidence=F, has=has)


def _back_motion(ctx):
    low = ctx.c["low"][:, 3:4]
    if np.isnan(low).mean() > 0.5:
        return None
    cm = dict(ctx.c); cm["low"] = low
    mot, Ms = C.motion_feats(cm)
    ok = np.array([np.isfinite(low[a:a + C.W]).mean() > 0.9 for a in ctx.starts])
    return G[np.argmax(Ms, 1)], ok


def k2(ctx):
    F, has = _pools(ctx)
    bm = _back_motion(ctx)
    if bm is not None:
        cad_b, ok = bm
        nb = _near(cad_b, ctx.moving & ok) & ~_near(ctx.cad, ctx.moving)
        F = F - 0.7 * nb
    return Result(native=None, evidence=F, has=has)


def _k3(lam):
    def run(ctx):
        F, has = _pools(ctx)
        B = _back(ctx)
        P = _maps(ctx, np.concatenate([B["zb"], B["xy"]], 1))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            Fb = np.nanmean(P, 1)
        Fb = np.where(np.isfinite(Fb), Fb, 0.0)
        F = F - lam * np.maximum(Fb, 0) * ctx.moving[:, None]
        return Result(native=None, evidence=F, has=has)
    return run


def k4(ctx, lags=2, ridge=1e-2):
    B = _back(ctx)
    Rb = np.concatenate([B["zb"], B["xy"]], 1).astype(float)                   # 4 back regressors
    mv, rs = _chest(ctx)
    near = _near(ctx.cad, ctx.moving)
    per = []
    for i, a in enumerate(ctx.starts):
        d, v = C.prep(mv[a:a + C.W].astype(float))
        if ctx.moving[i]:
            db, vb = C.prep(Rb[a:a + C.W])
            if vb.all():
                Z = np.concatenate([np.roll(db, L, 0) for L in range(-lags, lags + 1)], 1)
                Z = (Z - Z.mean(0)) / (Z.std(0) + 1e-12)
                A = Z.T @ Z
                coef = np.linalg.solve(A + ridge * np.trace(A) / len(A) * np.eye(len(A)), Z.T @ d)
                d = d - Z @ coef
        S = C.acf_score(d)
        per.append(np.where(v[:, None], S, np.nan))
    Fm, hm = _sqi(np.array(per), near)
    Fr, hr_ = _sqi(_maps(ctx, rs), near)
    return Result(native=None, evidence=np.where(ctx.moving[:, None], Fm, Fr), has=hm | hr_)


VARIANTS = {"K0_v6_local": v6_local, "K1a_back_cardiac_z": k1a, "K1b_back_cardiac_all": k1b,
            "K2_back_cadence_penalty": k2, "K3_back_discriminator_0.25": _k3(0.25),
            "K3_back_discriminator_0.5": _k3(0.5), "K3_back_discriminator_1.0": _k3(1.0),
            "K4_back_envelope_cancel": k4}
