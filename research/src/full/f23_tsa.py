"""Time-synchronous averaging (TSA) and subtraction of the step-locked component (gearbox diagnostics: McFadden PD,
'A revised model for the extraction of periodic waveforms by time domain averaging', MSSP 1(1), 1987; the 'residual
signal' = signal minus its synchronous average). Here the 'shaft' is the stride.
 1. stride events: maxima of the 0.5-5 Hz vertical acceleration (back sensor z if present, else chest-1 z) at least
    0.6 x stride period apart; stride period from the v6 cadence (2 / cadence).
 2. each stride of the chest envelope is resampled to 64 points (angular resampling); the synchronous average is the
    mean of the previous 8 strides (causal);
 3. the average is resampled back to each stride's length and subtracted -> residual envelope (heart is not
    stride-locked, so it survives);
 4. ACF score of the residual (evidence) / envelope spectrum (native). At rest the signal is unchanged.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import find_peaks

from src.full.common import ENV_FS, Result, envelope_outputs

SOURCE = "McFadden MSSP 1987 (TSA / residual signal)"
NR, K = 64, 8


def residual(env, low, cad_bpm_per_sample, moving_per_sample):
    out = env.copy()
    per = np.nanmedian(2 * 60 * ENV_FS / np.maximum(cad_bpm_per_sample, 40))
    pk, _ = find_peaks(np.nan_to_num(low), distance=max(5, int(0.6 * per)))
    hist = []
    for a, b in zip(pk[:-1], pk[1:]):
        if b - a < 10 or b - a > 3 * per:
            hist = []; continue
        seg = env[a:b]
        if np.isnan(seg).any():
            hist = []; continue
        r = np.interp(np.linspace(0, len(seg) - 1, NR), np.arange(len(seg)), seg)
        if len(hist) >= 3 and moving_per_sample[a]:
            avg = np.mean(hist[-K:], 0)
            out[a:b] = seg - np.interp(np.arange(len(seg)), np.linspace(0, len(seg) - 1, NR), avg)
        hist.append(r)
    return out


def run(ctx):
    E = ctx.c["rms_b20"][:, :3].astype(float)
    low = ctx.c["low"]
    lowz = low[:, 3] if np.isfinite(low[:, 3]).mean() > 0.5 else low[:, 0]
    m = len(E)
    cad = np.full(m, np.nan); mov = np.zeros(m, bool)
    for i in range(ctx.nw):
        b = ctx.end_env[i]
        cad[b - 50:b] = ctx.cad[i]; mov[b - 50:b] = ctx.moving[i]
    cad = np.where(np.isnan(cad), np.nanmedian(cad), cad)
    R = np.column_stack([residual(E[:, ch], lowz, cad, mov) for ch in range(3)])
    nw = ctx.nw
    Wn = np.zeros((nw, 3, 500)); val = np.zeros((nw, 3), bool)
    for i in range(nw):
        b = ctx.end_env[i]; a = b - 500
        w = R[a:b]
        val[i] = np.isnan(w).mean(0) < 0.1
        w = np.where(np.isnan(w), np.nanmedian(w, 0), w)
        Wn[i] = (np.nan_to_num(w) - np.nanmin(w, 0) + 1e-3).T
    F, has, nat = envelope_outputs(Wn, val)
    return Result(native=nat, evidence=F, has=has)


VARIANTS = {"F23_tsa_stride_residual": run}
