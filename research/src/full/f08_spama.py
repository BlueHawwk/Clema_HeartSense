"""SpaMA (Salehizadeh SMA, Dao D, Bolkhovsky J, Cho C, Mendelson Y, Chon KH. A novel time-varying spectral filtering
algorithm for reconstruction of motion artifact corrupted heart rate signals during intense physical activities using a
wearable photoplethysmogram sensor. Sensors 16(1):10, 2016) - implemented from the MDPI full text (methods part).
 1. resample to 20 Hz; periodogram (rectangular window, scaled by the window's ENBW) of 8 s windows every 2 s,
    frequency resolution 0.001 Hz (NFFT = 20000 at 20 Hz), range kept 0.5-3 Hz -> here 40-200 bpm (our HR range).
 2. PPG: the three highest spectral peaks; accelerometer: the single largest peak of each axis.
 3. a PPG peak 'similar' to an accelerometer peak is motion: tolerance not stated in the paper -> +-1 spectral
    resolution of the 8 s window (1/8 Hz = 7.5 bpm).
 4. first window: HR = highest PPG peak. Later: highest non-motion peak among the three (case 1: 2nd, case 2: 3rd);
    a candidate differing > 10 bpm from the previous HR is rejected and the previous HR is kept (case 2-C);
    no usable peak -> previous HR (real-time rule).
 (Stage 5, the sinusoidal PPG reconstruction, does not change the HR and is not needed.)
Mapping: 'PPG' = mean z-scored chest 20-60 Hz z envelope; accelerometer = x/y/z of the first chest sensor with data.
Evidence for the tail: the periodogram on the grid with motion peaks removed (+-1 resolution) .
"""
from __future__ import annotations

import numpy as np
from scipy.signal import resample_poly

from src.full.common import G, Result, hold, to_grid, zscore_map
from src.full.peaks import local_peaks

SOURCE = "Salehizadeh et al. Sensors 16(1):10, 2016 (MDPI full text, methods)"
FS, WIN_S, STEP, NFFT = 20, 8, 2, 20000
BPM = np.arange(NFFT // 2 + 1) * 60.0 * FS / NFFT
LO, HI = int(np.ceil(40 / BPM[1])), int(np.floor(200 / BPM[1]))
TOL = 60.0 / WIN_S


def periodogram(x):
    x = x - x.mean(0)
    return np.abs(np.fft.rfft(x, NFFT, axis=0)) ** 2 / (FS * len(x))


def run(ctx):
    x = ctx.ppg
    ok = np.isfinite(x)
    ppg = resample_poly(np.where(ok, x, 0.0), 2, 5)
    okA = [np.isfinite(ctx.acc3[:, s, 0]) for s in range(3)]
    nat = np.full(ctx.nw, np.nan); ev = np.zeros((ctx.nw, len(G))); has = np.zeros(ctx.nw, bool)
    prev = None
    n = FS * WIN_S
    for i in range(0, ctx.nw, STEP):
        be = ctx.end_env[i]; ae = be - 50 * WIN_S
        b = be * 2 // 5; a = b - n
        if a < 0 or (~ok[ae:be]).mean() > 0.1:
            nat[i] = np.nan if prev is None else prev
            continue
        s = next((k for k in range(3) if okA[k][ae:be].mean() > 0.9), None)
        acc = resample_poly(np.nan_to_num(ctx.acc3[ae:be, s, :]), 2, 5, axis=0) if s is not None else np.zeros((n, 3))
        P = periodogram(ppg[a:b])
        SA = periodogram(acc[:n])
        apk = [BPM[local_peaks(SA[:, ax], LO, HI)[0]] for ax in range(3) if local_peaks(SA[:, ax], LO, HI)] if s is not None else []
        top = local_peaks(P, LO, HI)[:3]
        clean = [k for k in top if not any(abs(BPM[k] - f) <= TOL for f in apk)]
        if prev is None:
            if top:
                prev = BPM[top[0]]
        elif clean:
            cand = BPM[clean[0]]
            if abs(cand - prev) <= 10:
                prev = cand
        nat[i] = np.nan if prev is None else prev
        Pc = P.copy()
        for f in apk:
            Pc[np.abs(BPM - f) <= TOL] = 0
        ev[i] = zscore_map(to_grid(BPM, Pc)); has[i] = True
    for i in range(ctx.nw):
        if i % STEP:
            ev[i] = ev[i - 1]; has[i] = has[i - 1]
    return Result(native=hold(nat, STEP), evidence=ev, has=has)


VARIANTS = {"F08_spama": run}
