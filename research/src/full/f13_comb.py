"""Cadence-tracking harmonic comb removal (adaptive comb filtering of a periodic interference with known, slowly
varying fundamental: Nehorai A. A minimal parameter adaptive notch filter with constrained poles and zeros, IEEE TASSP
1985; harmonic-regression form as in gait-artefact removal for wearable cardiac signals).
 1. step cadence f_s from the low-frequency (0.5-5 Hz) accelerometer spectrum (same motion features as v6); the gait
    interference is periodic with the stride frequency f_s / 2 and its harmonics.
 2. while moving: in every 10 s window, least-squares fit of sum_k a_k cos(2 pi k f_s/2 t) + b_k sin(...) for all
    k f_s/2 < 25 Hz to each chest envelope channel (equivalent to a comb of notches of bandwidth 1/10 s, recomputed every
    second, i.e. tracking the cadence) and subtraction; at rest the signal is unchanged.
 3. ACF score of the residual (evidence, common tail); native = envelope spectrum peak of the residual.
"""
from __future__ import annotations

import numpy as np

from src.full.common import ENV_FS, Result, env_windows, envelope_outputs

SOURCE = "Nehorai 1985 (adaptive comb/notch); harmonic regression removal"


def run(ctx):
    Xw, val = env_windows(ctx)
    n = Xw.shape[2]
    t = np.arange(n) / ENV_FS
    Y = Xw.copy()
    for i in range(ctx.nw):
        if not (ctx.moving[i] and val[i].any()):
            continue
        f0 = ctx.cad[i] / 60 / 2
        ks = np.arange(1, int((ENV_FS / 2 - 0.5) / f0) + 1)
        A = np.column_stack([np.cos(2 * np.pi * k * f0 * t) for k in ks] + [np.sin(2 * np.pi * k * f0 * t) for k in ks])
        coef, *_ = np.linalg.lstsq(A, Xw[i].T, rcond=None)
        Y[i] = Xw[i] - (A @ coef).T
    Y = Y - Y.min(axis=2, keepdims=True) + 1e-3                  # prep() expects a non-negative envelope
    F, has, nat = envelope_outputs(Y, val)
    return Result(native=nat, evidence=F, has=has)


VARIANTS = {"F13_cadence_comb": run}
