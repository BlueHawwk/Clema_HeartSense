"""Wavelet-based motion-artefact reduction in ambulatory SCG (Skoric J, et al. A wavelet-based approach for motion
artifact reduction in ambulatory seismocardiography. IEEE JTEHM 12:348-358, 2024, doi:10.1109/JTEHM.2024.3368291) -
from the Europe PMC full text (first third verbatim, rest from a summary; marked).
 1. resample to 200 Hz, 3rd-order Butterworth band-pass 3-50 Hz [summary].
 2. MODWT (undecimated, zero-phase filters) and reconstruction from sub-bands 1-3 only (verbatim: the cardiac signal
    lies 'primarily in the first three sub-bands'; constant selection). Wavelet family and number of levels not stated
    in the part read -> 'sym4', 6 levels (only D1-D3 are used, so the depth does not matter beyond 3).
    At 200 Hz: D1 50-100 Hz (empty after the 50 Hz low-pass), D2 25-50 Hz, D3 12.5-25 Hz.
 3. HR in the paper: the authors' ADA algorithm (not described there) - here the project read-outs: squared envelope at
    50 Hz -> ACF score (evidence, tail) / envelope spectrum peak (native). No thresholding (the paper selects bands,
    it does not shrink).
The earlier 'MODWT + universal soft threshold' version is kept as F11b (PROJECT ADAPTATION).
F27 (same paper, second stage) is in f27_skoric_tfmask_nmf.py.
"""
from __future__ import annotations

import numpy as np
import pywt
from scipy.signal import butter, resample_poly, sosfilt

from src.full.common import FS, Result, envelope_outputs

SOURCE = "Skoric et al. IEEE JTEHM 12:348-358, 2024 (Europe PMC full text, partly)"
SR, LEV, DEC, N = 200, 6, 4, 500
SOS = butter(3, (3, 50), btype="bandpass", fs=SR, output="sos")


def modwt_mra(x, keep):
    n = len(x); m = 2 ** LEV
    xp = np.pad(x, (0, (-n) % m))
    co = pywt.swt(xp, "sym4", level=LEV, trim_approx=True, norm=True)      # [cA6, cD6, ..., cD1]
    out = [np.zeros_like(co[0])] + [d if (LEV - k) in keep else np.zeros_like(d) for k, d in enumerate(co[1:])]
    return pywt.iswt(out, "sym4", norm=True)[:n]


def shrink(x):
    n = len(x); m = 2 ** LEV
    xp = np.pad(x, (0, (-n) % m))
    co = pywt.swt(xp, "sym4", level=LEV, trim_approx=True, norm=True)
    out = [np.zeros_like(co[0])]
    W = 10 * SR
    for k, d in enumerate(co[1:]):
        if LEV - k not in (1, 2, 3):
            out.append(np.zeros_like(d)); continue
        y = np.empty_like(d)
        for a in range(0, len(d), SR):
            s = np.median(np.abs(d[max(0, a - W):a + SR])) / 0.6745
            blk = d[a:a + SR]
            y[a:a + SR] = np.sign(blk) * np.maximum(np.abs(blk) - s * np.sqrt(2 * np.log(W)), 0)
        out.append(y)
    return pywt.iswt(out, "sym4", norm=True)[:n]


def run(ctx, how="select"):
    nw = ctx.nw
    Wn = np.zeros((nw, 3, N)); val = np.zeros((nw, 3), bool)
    for ch in range(3):
        x = ctx.z_raw[:, ch]
        if np.isnan(x).mean() > 0.9:
            continue
        y = sosfilt(SOS, resample_poly(np.nan_to_num(x - np.nanmean(x)), 2, 5))
        y = modwt_mra(y, (1, 2, 3)) if how == "select" else shrink(y)
        m = len(y) // DEC
        se = (y[: m * DEC] ** 2).reshape(m, DEC).mean(1)
        nanm = np.isnan(x[: m * 10]).reshape(m, 10).any(1) if len(x) >= m * 10 else np.zeros(m, bool)
        for i in range(nw):
            b = ctx.end_env[i]; a = b - N
            if a >= 0 and b <= m and nanm[a:b].mean() < 0.1:
                Wn[i, ch] = se[a:b]; val[i, ch] = True
    F, has, nat = envelope_outputs(Wn, val)
    return Result(native=nat, evidence=F, has=has)


VARIANTS = {"F11_modwt_skoric_subbands123": run, "F11b_modwt_softthresh_adapt": lambda c: run(c, "shrink")}
