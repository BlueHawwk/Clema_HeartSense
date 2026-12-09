"""JOSS (Zhang, IEEE TBME 2015, arXiv:1503.00688): joint sparse spectrum reconstruction of PPG + accelerometer with
regularized M-FOCUSS (multiple measurement vectors), spectral subtraction of the accelerometer spectra, spectral peak
tracking with verification and discovery.

Mapping: 'PPG' = mean z-scored chest z envelope (20-60 Hz), accelerometer = chest-1 x/y/z (see common.py).
Steps (paper -> here)
 1. 2nd-order Butterworth 0.4-4 Hz, resample to 25 Hz, window 8 s (200 samples), step 2 s.
 2. Y = [ppg, ax, ay, az], each normalised to unit variance (mean removed).
 3. Phi = 200 x 1024 Fourier dictionary (no pruning), M-FOCUSS p = 0.8, lambda = 1e-10, 4 iterations.
 4. spectra = |X|^2 per column; C_i = max over the 3 accelerometer spectra; P = P - C; zero everything < max(P)/4.
 5. initialisation: kurtosis of the PPG spectrum in 0.8-2.5 Hz > 10 -> HR = highest peak there; otherwise no output.
 6. selection: up to 3 peaks in prev +- 15 bins -> closest to prev (tie: trend from a local linear fit of the last 10);
    none -> highest peak in prev +- 25 bins; none -> keep previous.
 7. verification: |change| > 12 BPM -> keep previous. Discovery after 3 consecutive rejected windows ('multiple' in the
    paper, number not stated): prediction from a quadratic fit to the last 30 estimates (the paper's 'Smoother' is not
    described), highest peak within prediction +- 30 bins.
Bin = 25/1024 Hz = 1.46 BPM. Outputs: native (held 2 s, NaN before initialisation), evidence = cleaned spectrum.
"""
from __future__ import annotations

import numpy as np
from scipy.signal import butter, sosfilt
from scipy.stats import kurtosis

from src.full.common import G, Result, hold, to_grid, zscore_map
from src.full.peaks import local_peaks, poly_predict
from src.full.sparse import fourier_dictionary, m_focuss

SOURCE = "Zhang Z. Photoplethysmography-based heart rate monitoring in physical activities via joint sparse spectrum reconstruction. IEEE TBME 62(8), 2015"
FS, WIN_S, STEP, N = 25, 8, 2, 1024
M = FS * WIN_S
BPM_BIN = 60.0 * FS / N
PHI = fourier_dictionary(M, N)
D1, D2, D3 = 15, 25, 30
LO, HI = int(np.ceil(40 / BPM_BIN)), int(np.floor(200 / BPM_BIN))
SOS = butter(2, (0.4, 4.0), btype="bandpass", fs=50, output="sos")


def spectra(Y):
    Y = (Y - Y.mean(0)) / (Y.std(0) + 1e-12)
    X = m_focuss(PHI, Y.astype(complex), p=0.8, lam=1e-10, iters=4)
    S = np.abs(X[: N // 2 + 1]) ** 2
    P = S[:, 0] - S[:, 1:].max(axis=1)
    P = np.where(P < P.max() / 4, 0.0, P)
    return P, S[:, 0]


class Tracker:
    def __init__(self):
        self.prev, self.hist, self.rej = None, [], 0

    def step(self, P, Sppg):
        if self.prev is None:
            a, b = int(0.8 / (FS / N)), int(2.5 / (FS / N))
            if kurtosis(Sppg[a:b + 1], fisher=False) > 10:
                self.prev = a + int(np.argmax(Sppg[a:b + 1])); self.hist.append(self.prev)
            return self.prev
        prev = self.prev
        pk = local_peaks(P, prev - D1, prev + D1)[:3]
        if pk:
            d = [abs(k - prev) for k in pk]
            best = [k for k, dd in zip(pk, d) if dd == min(d)]
            if len(best) > 1:
                pred = poly_predict(self.hist[-10:], 1)
                cur = min(best, key=lambda k: abs(k - pred))
            else:
                cur = best[0]
        else:
            pk = local_peaks(P, prev - D2, prev + D2)
            cur = pk[0] if pk else prev
        if abs(cur - prev) * BPM_BIN > 12:
            cur = prev; self.rej += 1
        else:
            self.rej = 0
        if self.rej >= 3:
            pred = int(round(poly_predict(self.hist[-30:], 2)))
            pk = local_peaks(P, pred - D3, pred + D3)
            if pk:
                cur = pk[0]
            self.rej = 0
        cur = int(np.clip(cur, LO, HI))
        self.prev = cur; self.hist.append(cur)
        return cur


def run(ctx):
    x = ctx.ppg
    ok = np.isfinite(x)
    ppg = sosfilt(SOS, np.where(ok, x, 0.0))[::2]
    A = ctx.acc3
    f_bpm = np.arange(N // 2 + 1) * BPM_BIN
    nat = np.full(ctx.nw, np.nan); ev = np.zeros((ctx.nw, len(G))); has = np.zeros(ctx.nw, bool)
    tr = Tracker()
    for i in range(0, ctx.nw, STEP):
        b = ctx.end_env[i] // 2; a = b - M
        if a < 0 or (~ok[2 * a:2 * b]).mean() > 0.1:
            nat[i] = np.nan if tr.prev is None else tr.prev * BPM_BIN
            continue
        acc = None
        for s in range(3):
            w = A[2 * a:2 * b, s, :]
            if np.isnan(w).mean() < 0.1:
                acc = sosfilt(SOS, np.nan_to_num(w), axis=0)[::2]; break
        if acc is None:
            acc = np.zeros((M, 3))
        P, Sppg = spectra(np.column_stack([ppg[a:b], acc[:M]]))
        n = tr.step(P, Sppg)
        nat[i] = np.nan if n is None else n * BPM_BIN
        ev[i] = zscore_map(to_grid(f_bpm, P)); has[i] = True
    for i in range(ctx.nw):
        if i % STEP:
            ev[i] = ev[i - 1]; has[i] = has[i - 1]
    return Result(native=hold(nat, STEP), evidence=ev, has=has)


VARIANTS = {"F06_joss": run}
