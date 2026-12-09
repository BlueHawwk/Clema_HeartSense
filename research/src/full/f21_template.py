"""Template matching (Centracchio J, Parlato S, Esposito D, Bifulco P, Andreozzi E. ECG-free heartbeat detection in
seismocardiography signals via template matching. Sensors 23(10):4684, 2023) - implemented from the MDPI full text.
 1. SCG z axis, (paper: resampled to 1 kHz; here kept at 500 Hz), 4th-order zero-lag Butterworth band-pass 7-30 Hz
    (filtfilt - non-causal, as in the paper; this is an offline method).
 2. template = ONE heartbeat chosen manually (paper). Automatic stand-in (no labels, no ECG): in the first 30 s with
    data, candidate beats at the 20-60 Hz envelope maxima >= 0.33 s apart; the template is the candidate that
    correlates best on average with the others (medoid beat). Paper case 1 (systolic + diastolic complexes, 50/77
    recordings): template from 0.1 s before the systolic peak to 0.45 s after it.
 3. NCC (eq. 1) between SCG and template at every lag.
 4. MATLAB findpeaks on the NCC: MinPeakProminence = 0.5 (case 1), MinPeakDistance = 500 ms; template fixed.
 5. IBI = differences of consecutive NCC peaks; per 10 s window HR = 60 / median IBI (native); evidence = kernel
    density of the instantaneous HR (tail). Channel per window: lowest IBI IQR.
Note: MinPeakDistance 500 ms caps HR at 120 bpm (the paper's data are patients at rest). Variants:
 F21b (adaptation) MinPeakDistance 0.33 s; F21c (adaptation) as F21b + template update T <- 0.95 T + 0.05 beat for
 beats with NCC > 0.6.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import butter, filtfilt, find_peaks

from src.full.common import FS, G, Result, zscore_map

SOURCE = "Centracchio et al. Sensors 23(10):4684, 2023 (MDPI full text)"
PRE, POST = int(0.1 * FS), int(0.45 * FS)
L = PRE + POST
B, A = butter(4, (7, 30), btype="bandpass", fs=FS)


def ncc(x, T):
    T = (T - T.mean()) / (np.sqrt(((T - T.mean()) ** 2).sum()) + 1e-12)
    num = np.convolve(x, T[::-1], "valid")
    cs = np.cumsum(np.r_[0, x]); cs2 = np.cumsum(np.r_[0, x ** 2])
    s = cs[L:] - cs[:-L]; s2 = cs2[L:] - cs2[:-L]
    return num / np.sqrt(np.maximum(s2 - s ** 2 / L, 1e-12))


def template(x, env):
    ok = np.flatnonzero(np.isfinite(env))
    if len(ok) < 30 * FS:
        return None
    a = ok[0]
    seg = np.nan_to_num(env[a:a + 30 * FS])
    pk, _ = find_peaks(seg, distance=int(0.33 * FS), height=np.percentile(seg, 75))
    pk = pk + a
    pk = pk[(pk - PRE >= 0) & (pk + POST <= len(x))]
    if len(pk) < 5:
        return None
    Bt = np.array([x[p - PRE:p + POST] for p in pk])
    C = np.corrcoef(Bt)
    return Bt[int(np.argmax(np.nanmean(C, 1)))]


def beats(x, T, dist, adaptive):
    if not adaptive:
        r = ncc(x, T)
        b, _ = find_peaks(r, prominence=0.5, distance=dist)
        return b + PRE
    out = []
    for s in range(0, len(x) - L, 10 * FS):
        seg = x[s:min(len(x), s + 10 * FS + L)]
        r = ncc(seg, T)
        b, _ = find_peaks(r, prominence=0.5, distance=dist)
        for p in b:
            if r[p] > 0.6:
                T = 0.95 * T + 0.05 * seg[p:p + L]
        out += list(b + s + PRE)
    return np.unique(np.array(out, int))


def run(ctx, dist_s=0.5, adaptive=False):
    env = np.abs(ctx.z_band(20, 60))
    bl = []
    for ch in range(3):
        z = ctx.z_raw[:, ch]
        if np.isnan(z).mean() > 0.9:
            bl.append(np.array([], int)); continue
        x = filtfilt(B, A, np.nan_to_num(z - np.nanmean(z)))
        x[np.isnan(z)] = 0
        T = template(x, env[:, ch])
        bl.append(np.array([], int) if T is None else beats(x, T, int(dist_s * FS), adaptive))
    nat = np.full(ctx.nw, np.nan); ev = np.zeros((ctx.nw, len(G))); has = np.zeros(ctx.nw, bool)
    for i in range(ctx.nw):
        b = ctx.end_raw[i]; a = b - 10 * FS
        best = None
        for t in bl:
            ibi = np.diff(t[(t >= a) & (t < b)]) / FS
            ibi = ibi[(ibi >= 0.3) & (ibi <= 1.5)]
            if len(ibi) < 4:
                continue
            q = np.subtract(*np.percentile(ibi, [75, 25]))
            if best is None or q < best[0]:
                best = (q, ibi)
        if best is None:
            continue
        hr = 60 / best[1]
        nat[i] = np.median(hr); has[i] = True
        ev[i] = zscore_map(np.exp(-0.5 * ((G[None] - hr[:, None]) / 3) ** 2).sum(0))
    return Result(native=nat, evidence=ev, has=has)


VARIANTS = {"F21_template_centracchio": run,
            "F21b_template_dist033_adapt": lambda c: run(c, 0.33),
            "F21c_template_dist033_update_adapt": lambda c: run(c, 0.33, True)}
