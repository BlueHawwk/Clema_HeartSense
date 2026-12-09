"""H5: step-locked template subtraction (adapted from artifact-template subtraction used for MRI/pacing artifacts in
ECG/EEG and synchronous averaging in gear diagnostics).

1. step events from the 0.7-4 Hz vertical-ish acceleration magnitude (sum over sensors) - CAUSAL peak picking
2. for every channel (band-passed signal at 500 Hz), the waveform following each step is averaged over the previous
   K steps (running template, time-warped to the current step interval) and subtracted.
   Cardiac activity is (in general) not phase-locked to steps, so it averages out of the template.
Works on raw band signals so that the envelope is computed AFTER removing step energy.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import butter, sosfilt, find_peaks

FS = 500.0


def step_events(acc, fs=FS, min_interval=0.28, causal=True):
    """Step times (sample idx) from summed magnitude of available sensors, band 0.7-6 Hz."""
    mag = np.linalg.norm(acc, axis=2)                       # (n,4)
    m = np.nanmean(mag - np.nanmedian(mag, axis=0), axis=1)
    m = np.nan_to_num(m)
    sos = butter(2, (0.7, 6.0), btype="bandpass", fs=fs, output="sos")
    x = sosfilt(sos, m) if causal else sosfilt(sos, m[::-1])[::-1]
    # adaptive height: 0.5 x running RMS (2 s)
    from scipy.ndimage import uniform_filter1d
    rms = np.sqrt(uniform_filter1d(x ** 2, int(2 * fs)))
    pk, _ = find_peaks(x, distance=int(min_interval * fs), height=0.5 * rms + 0.05)
    return pk, x


def subtract_templates(y, steps, K=8, pre=0.05, fs=FS, warp=True, min_rms_ratio=0.0):
    """y (n, c) band-passed signal; returns y - running step template. Before the first K steps nothing is removed."""
    y = np.nan_to_num(y)
    out = y.copy()
    n, c = y.shape
    if len(steps) < K + 2:
        return out
    L_pre = int(pre * fs)
    seg_bounds = [(max(0, s - L_pre), steps[i + 1] - L_pre if i + 1 < len(steps) else min(n, s + int(1.0 * fs)))
                  for i, s in enumerate(steps)]
    base_len = 256
    hist = []
    for i, (a, b) in enumerate(seg_bounds):
        Ln = b - a
        if Ln < 20 or Ln > 2.0 * fs:
            hist = []
            continue
        seg = y[a:b]
        grid = np.linspace(0, 1, base_len)
        loc = np.linspace(0, 1, Ln)
        if len(hist) >= K:
            T = np.mean(hist[-K:], axis=0)                     # (base_len, c)
            Tw = np.stack([np.interp(loc, grid, T[:, j]) for j in range(c)], 1) if warp else T[:Ln]
            # least-squares gain per channel (amplitude varies step to step)
            g = (seg * Tw).sum(0) / ((Tw * Tw).sum(0) + 1e-12)
            g = np.clip(g, 0, 1.5)
            out[a:b] = seg - g * Tw
        hist.append(np.stack([np.interp(grid, loc, seg[:, j]) for j in range(c)], 1))
        if len(hist) > 4 * K:
            hist = hist[-K:]
    return out
