"""Cepstrum analysis + sensor fusion (Zhu Y, Fook VFS, Hao EJ, Maniyeri J, Guan C, Zhang H, Phua EJ, Biswas J.
Heart rate estimation from FBG sensors using cepstrum analysis and sensor fusion. IEEE EMBC 2014, pp. 5365-5368) -
implemented from the full text.
 1. BCG = raw sensor signal band-passed 0.5-20 Hz; sampling 250 Hz (here chest z 500 Hz -> 4th-order Butterworth
    0.5-20 Hz, decimation to 250 Hz).
 2. cepstrum of a 3 s window, cepstrogram with 0.04 s step (real cepstrum IFFT(log|FFT|), Hann window - window type
    not stated).
 3. smoothing: low-pass filtering of the cepstrum along the lag axis (cut-off values not stated -> two levels:
    Gaussian smoothing sigma = 12 and 4 lag samples).
 4. fusion: maximum of each lag bin over the sensors of the array (here the 3 chest sensors).
 5. multi-level peak detection: the major peak of the more smoothed cepstrum in the lag range 0.4-1.5 s, then the peak
    of the finer level within +-10 % of that lag (range rule not stated).
 6. per 10 s window (step 1 s): R = 60 SR / exp(mean log L_i) over the peaks L_i of the cepstrogram frames in the
    window (eq. 1-3); weight W = sum of peak magnitudes (eq. 4). The paper gates outputs with W >= 8.5 (an absolute
    value for its sensor) - here no gate (native coverage 100 %); W is reported as confidence.
    Lag range: the paper uses 0.4-1.5 s (40-150 bpm); our reference reaches 167 bpm -> 0.36-1.5 s (40-167 bpm) in
    variant F18 and the paper's exact range in F18b.
Variant F18c (project adaptation): the same pipeline on the 20-60 Hz chest envelope (the SCG analogue of the BCG
waveform). Evidence: mean fused smoothed cepstrum of the window on the bpm grid.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import butter, sosfilt

from src.full.common import ENV_FS, FS, G, Result, zscore_map

SOURCE = "Zhu et al. IEEE EMBC 2014 (full text read)"
SOS = butter(4, (0.5, 20), btype="bandpass", fs=FS, output="sos")


def cepstrogram(x, sr, win_s=3.0, step_s=0.04):
    n = int(win_s * sr); st = max(1, int(round(step_s * sr)))
    fr = np.lib.stride_tricks.sliding_window_view(x, n)[::st]
    fr = (fr - fr.mean(1, keepdims=True)) * np.hanning(n)
    P = np.abs(np.fft.rfft(fr, axis=1)) ** 2
    return np.fft.irfft(np.log(P + 1e-12 * P.max(1, keepdims=True) + 1e-30), axis=1)[:, : n // 2], st


def run(ctx, lag=(0.36, 1.5), source="raw"):
    if source == "raw":
        X = ctx.z_raw
        sr = 250
        sig = []
        for ch in range(3):
            x = X[:, ch]
            nan = np.isnan(x)
            y = sosfilt(SOS, np.nan_to_num(x - np.nanmean(x)))[::2]
            y[nan[::2]] = np.nan
            sig.append(y)
        sig = np.array(sig).T
    else:
        sr = ENV_FS
        sig = ctx.c["rms_b20"][:, :3].astype(float)
    lo, hi = int(lag[0] * sr), int(lag[1] * sr)
    ceps = []; bad = []
    for ch in range(3):
        x = sig[:, ch]
        if np.isnan(x).mean() > 0.9:
            ceps.append(None); continue
        c, st = cepstrogram(np.nan_to_num(x - np.nanmean(x)), sr)
        nanf = np.lib.stride_tricks.sliding_window_view(np.isnan(x), int(3 * sr))[::st].mean(1) > 0.1
        c[nanf] = -np.inf
        ceps.append(c)
    valid = [c for c in ceps if c is not None]
    nat = np.full(ctx.nw, np.nan); ev = np.zeros((ctx.nw, len(G))); has = np.zeros(ctx.nw, bool); conf = np.full(ctx.nw, np.nan)
    if not valid:
        return Result(native=nat, evidence=ev, has=has)
    m = min(len(c) for c in valid)
    hi = min(hi, valid[0].shape[1] - 1)
    Cf = np.max([c[:m] for c in valid], 0)                         # fusion: max over sensors per lag bin
    ok = np.isfinite(Cf).all(1)
    Cf = np.where(np.isfinite(Cf), Cf, 0.0)
    coarse = gaussian_filter1d(Cf, 12 * sr / 250, axis=1); fine = gaussian_filter1d(Cf, 4 * sr / 250, axis=1)
    k1 = lo + np.argmax(coarse[:, lo:hi + 1], 1)
    L = np.empty(m); Mg = np.empty(m)
    for j in range(m):
        a, b = max(lo, int(k1[j] * 0.9)), min(hi, int(k1[j] * 1.1) + 1)
        k = a + int(np.argmax(fine[j, a:b])); L[j] = k; Mg[j] = fine[j, k]
    fs_frames = 1 / 0.04
    t_end = (np.arange(m) * st + int(3 * sr)) / sr                  # end time of each cepstrum frame (s)
    lags = np.arange(fine.shape[1]) / sr
    bpm_l = 60 / np.maximum(lags, 1e-9)
    for i in range(ctx.nw):
        te = ctx.end_env[i] / ENV_FS
        sel = (t_end > te - 10) & (t_end <= te) & ok
        if sel.sum() < 0.5 * 10 * fs_frames:
            continue
        nat[i] = 60 * sr / np.exp(np.mean(np.log(L[sel])))
        conf[i] = Mg[sel].sum(); has[i] = True
        prof = fine[sel].mean(0)
        ev[i] = zscore_map(np.interp(G, bpm_l[lo:hi + 1][::-1], prof[lo:hi + 1][::-1], left=prof[hi], right=prof[lo]))
    return Result(native=nat, evidence=ev, has=has, conf=conf)


VARIANTS = {"F18_cepstrum_fusion_zhu": run,
            "F18b_cepstrum_zhu_lag0.4": lambda c: run(c, lag=(0.4, 1.5)),
            "F18c_cepstrum_zhu_on_envelope": lambda c: run(c, source="env")}
