"""Bridge for the project's own iteration-2/3 ideas (src/methods/*), run unchanged on all recordings R01-R17 and fed to
the same tail as v6, so that they are compared with v6 on the same data:
  H5  step-template subtraction on the raw 20-60 Hz band (catalogue #37; gear-diagnostics/MRI-artefact idea)
  H17 gait-phase cyclostationary normalisation of the envelope (#54)
  H18 masked ('slotted') ACF over quiet gait phases (#55)
  H19 cross-sensor least-squares common-mode cancellation (#56)
Evidence = v6-style ACF score (0.5 A1 + 0.5 max(A2, 0) - 0.3 max(AH, 0)) over the chest z channels (back excluded,
as in v6), mean over bands. Not bridged: H12 candidate ranking GBM and H20 physiological prior (both trained on Polar
labels), H22 self-learned beat template (v6 uses the generic-template matched filter, #69, which superseded it).
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import uniform_filter1d

from src.bench import core as C
from src.full.common import G, Result, envelope_outputs
from src.methods import crosscancel as CC, cyclo as CY, spectral_tracker as ST
from src.methods.step_template import step_events, subtract_templates

Z_CHEST = [i for i, (s, a) in enumerate(ST.CHANNELS) if a == "z" and s < 3]


def _score(A1, A2, AH):
    return 0.5 * A1 + 0.5 * np.maximum(A2, 0) - 0.3 * np.maximum(AH, 0)


def _fit(ctx, S):
    """S (nw', G) windows from 0 with 1 s hop -> align to ctx.nw (same grid start)."""
    nw = ctx.nw
    out = np.zeros((nw, len(G))); has = np.zeros(nw, bool)
    k = min(nw, len(S))
    ok = np.isfinite(S[:k]).all(1)
    out[:k][ok] = S[:k][ok]; has[:k] = ok
    return Result(native=None, evidence=out, has=has)


def _from_pre(ctx, P, key, chans):
    A1, A2, AH = (P[f"A1{key}"], P[f"A2{key}"], P[f"AH{key}"])
    S = _score(A1[:, :, chans], A2[:, :, chans], AH[:, :, chans])      # (nw, nb, ch, G)
    with np.errstate(invalid="ignore"):
        S = np.nanmean(S.reshape(len(S), -1, len(G)), 1)
    return _fit(ctx, S)


def h17(ctx):
    return _from_pre(ctx, CY.precompute_cyclo(ctx.seg), "c", Z_CHEST)


def h18(ctx):
    return _from_pre(ctx, CY.precompute_masked(ctx.seg), "m", Z_CHEST)


def h19(ctx):
    return _from_pre(ctx, CC.precompute_cc(ctx.seg), "x", [0, 1, 2])


def h5(ctx):
    steps, _ = step_events(ctx.seg.acc)
    y = ctx.z_band(20, 60)
    nan = np.isnan(y)
    y1 = subtract_templates(y, steps, K=8)
    e = np.sqrt(np.maximum(uniform_filter1d(np.nan_to_num(y1) ** 2, 20, axis=0), 0))
    e[nan] = np.nan
    e = e[::10]
    Wn = np.zeros((ctx.nw, 3, 500)); val = np.zeros((ctx.nw, 3), bool)
    for i in range(ctx.nw):
        b = min(ctx.end_env[i], len(e)); a = b - 500
        if a < 0:
            continue
        w = e[a:b]
        val[i] = np.isnan(w).mean(0) < 0.1
        Wn[i] = np.nan_to_num(w).T
    F, has, _ = envelope_outputs(Wn, val)
    return Result(native=None, evidence=F, has=has)


VARIANTS = {"P_H5_step_template_raw": h5, "P_H17_cyclo_normalise": h17, "P_H18_masked_acf": h18,
            "P_H19_crosscancel": h19}
