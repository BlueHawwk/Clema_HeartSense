"""TROIKA (Zhang, Pi, Liu, IEEE TBME 2015, arXiv:1409.5181): signal decomposition (SSA) + sparse signal
reconstruction (regularized FOCUSS) + spectral peak tracking with verification.

Mapping to the vest: the 'PPG' is the cardiac pulse train = mean z-scored 20-60 Hz z envelope of the chest sensors
(50 Hz); the 3-axis accelerometer reference is chest-1 x/y/z band-passed 0.4-5 Hz (first chest sensor with data).

Steps (paper -> here)
 1. band-pass 0.4-5 Hz (filter order not stated -> 4th-order Butterworth, causal), window 8 s, step 2 s.
 2. accelerometer dominant frequencies: periodogram (4096 points) of each axis, peaks > 50% of that axis' maximum;
    remove from that set +-D around the fundamental and harmonics of the previous HR, D = 0.3 Hz (paper: D = 10 bins
    at 125 Hz / 4096 = 0.31 Hz).
 3. SSA: embedding L = 0.4 M (paper 400 of 1000), SVD, grouping of elementary components, diagonal averaging;
    a group is discarded when its dominant frequency lies in the accelerometer set.
    Grouping: the paper clusters singular values (algorithm not stated); here components are grouped by equal
    dominant frequency (+-1 bin), the standard way periodic SSA pairs are identified.
 4. second-order temporal difference.
 5. SSR: Phi[m, n] = exp(j 2 pi m n / N), N = 4096, columns pruned to the band as in the paper
    ([1, (5 + 2) Hz] and its mirror), regularized FOCUSS p = 0.8, lambda = 0.1, 5 iterations.
 6. spectral peak tracking: R0 = prev +- Ds, R1 = 2 x R0 (harmonic range), up to 3 peaks >= 30% of the highest peak in
    R0; Case 1 harmonic pair -> fundamental; Case 2 closest to previous; Case 3 keep previous.
    Verification: change >= theta -> move only tau towards it; 3 windows stuck -> step 2 bins along the trend of a
    3rd-order polynomial fit to the last 20 estimates (|trend| >= 3 BPM).
    All bin parameters are converted to BPM from the paper's grid (1.83 BPM/bin): Ds = 16 bins = 29 BPM,
    theta = 6 bins = 11 BPM, tau = 2 bins = 3.7 BPM; our grid is 0.73 BPM/bin.
 7. initialisation: the paper asks the user to keep still for the first seconds and takes the highest peak; here the
    highest peak in 40-200 BPM of the first valid window (most recordings start at rest).
Variant F05b: identical but without step 4 (see VARIANTS).
Outputs: native = tracked HR (held between 2 s steps); evidence = sparse spectrum on the grid (tail mode).
"""
from __future__ import annotations

import numpy as np

from src.full.common import G, Result, bandpass, hold, to_grid, zscore_map
from src.full.peaks import local_peaks, poly_predict
from src.full.sparse import fourier_dictionary, m_focuss

SOURCE = "Zhang Z, Pi Z, Liu B. TROIKA. IEEE TBME 62(2):522-531, 2015"
FS, WIN_S, STEP = 50, 8, 2
M, N = WIN_S * FS, 4096
BPM_BIN = 60.0 * FS / N
D_ACC = int(round(0.3 / (FS / N)))
DS = int(round(29.0 / BPM_BIN)); THETA = int(round(11.0 / BPM_BIN)); TAU = int(round(3.7 / BPM_BIN))
TOL_H = int(round(3.7 / BPM_BIN))                       # harmonic-relation tolerance (not stated: 2 paper bins)
LO, HI = int(np.ceil(40 / BPM_BIN)), int(np.floor(200 / BPM_BIN))
COLS_POS = np.arange(1, int((5.0 + 2.0) / (FS / N)) + 1)
COLS = np.concatenate([COLS_POS, N - COLS_POS])
PHI = fourier_dictionary(M - 2, N, COLS)
L_SSA = int(0.4 * M)


def acc_bins(acc, prev_bin):
    S = np.abs(np.fft.rfft(acc - acc.mean(0), N, axis=0)) ** 2
    F = set()
    for a in range(acc.shape[1]):
        F |= set(local_peaks(S[:, a], 1, None, 0.5))
    if prev_bin is not None:
        for h in (1, 2, 3):
            c = h * prev_bin
            F -= set(range(c - D_ACC, c + D_ACC + 1))
    return F


def ssa_clean(y, Facc):
    L, K = L_SSA, len(y) - L_SSA + 1
    H = np.lib.stride_tricks.sliding_window_view(y, K)          # (L, K), H[i, j] = y[i + j]
    U, s, Vt = np.linalg.svd(H, full_matrices=False)
    k = s > 1e-3 * s[0]
    U, s, V = U[:, k], s[k], Vt[k].T
    nf = 1 << int(np.ceil(np.log2(L + K)))
    RC = np.fft.irfft(np.fft.rfft(U, nf, axis=0) * np.fft.rfft(V * s, nf, axis=0), nf, axis=0)[: len(y)]
    cnt = np.convolve(np.ones(L), np.ones(K))[: len(y)]
    RC /= cnt[:, None]
    dom = np.argmax(np.abs(np.fft.rfft(RC, N, axis=0))[1:], axis=0) + 1
    groups = {}
    for i, b in enumerate(dom):                                  # group components with the same dominant frequency
        key = next((g for g in groups if abs(g - b) <= 1), b)
        groups.setdefault(key, []).append(i)
    keep = np.zeros(len(y))
    for b, idx in groups.items():
        if not any(abs(b - f) <= 1 for f in Facc):
            keep += RC[:, idx].sum(1)
    return keep if np.any(keep) else y


def sparse_spectrum(d):
    d = (d - d.mean()) / (d.std() + 1e-12)
    x = m_focuss(PHI, d.astype(complex), p=0.8, lam=0.1, iters=5)[:, 0]
    S = np.zeros(N // 2 + 1)
    n = len(COLS_POS)
    S[COLS_POS] = np.abs(x[:n]) ** 2 + np.abs(x[n:]) ** 2
    return S


class Tracker:
    def __init__(self):
        self.prev, self.stuck, self.hist = None, 0, []

    def step(self, S):
        if self.prev is None:
            pk = local_peaks(S, LO, HI)
            if not pk:
                return None
            self.prev = pk[0]; self.hist.append(self.prev * BPM_BIN)
            return self.prev
        Np = self.prev
        r0lo, r0hi = Np - DS, Np + DS
        eta = 0.3 * S[max(r0lo, 0):r0hi + 1].max()
        p0 = [k for k in local_peaks(S, r0lo, r0hi) if S[k] >= eta][:3]
        p1 = [k for k in local_peaks(S, 2 * r0lo, 2 * r0hi) if S[k] >= eta][:3]
        pair = [a for a in p0 if any(abs(b - 2 * a) <= TOL_H for b in p1)]
        if pair:
            Nh = min(pair, key=lambda a: abs(a - Np))                    # Case 1
        elif p0 or p1:
            cand = p0 + [int(round(b / 2)) for b in p1]
            Nh = min(cand, key=lambda a: abs(a - Np))                     # Case 2
        else:
            Nh = Np                                                        # Case 3
        if Nh - Np >= THETA:
            Nc = Np + TAU
        elif Nh - Np <= -THETA:
            Nc = Np - TAU
        else:
            Nc = Nh
        self.stuck = self.stuck + 1 if Nc == Np else 0
        if self.stuck >= 3:
            tr = poly_predict(self.hist[-20:], 3) - Np * BPM_BIN
            ntr = 1 if tr >= 3 else (-1 if tr <= -3 else 0)
            Nc = Np + 2 * ntr * int(round(1.83 / BPM_BIN))
            self.stuck = 0
        Nc = int(np.clip(Nc, LO, HI))
        self.prev = Nc; self.hist.append(Nc * BPM_BIN)
        return Nc


def run(ctx, td=True):
    x = ctx.ppg
    ok = np.isfinite(x)
    y_all = bandpass(np.where(ok, x, 0.0), 0.4, 5.0, FS)
    f_bpm = np.arange(N // 2 + 1) * BPM_BIN
    nat = np.full(ctx.nw, np.nan); ev = np.zeros((ctx.nw, len(G))); has = np.zeros(ctx.nw, bool)
    tr = Tracker()
    for i in range(0, ctx.nw, STEP):
        b = ctx.end_env[i]; a = b - M
        if a < 0 or (~ok[a:b]).mean() > 0.1:
            nat[i] = np.nan if tr.prev is None else tr.prev * BPM_BIN
            continue
        acc, aok = ctx.acc_ref_win(i, WIN_S)
        y = y_all[a:b]
        Facc = acc_bins(acc, tr.prev) if aok else set()
        yc = ssa_clean(y, Facc)
        S = sparse_spectrum(np.diff(yc, 2) if td else yc[1:-1])
        n = tr.step(S)
        nat[i] = np.nan if n is None else n * BPM_BIN
        ev[i] = zscore_map(to_grid(f_bpm, S)); has[i] = True
    for i in range(ctx.nw):
        if i % STEP:
            ev[i] = ev[i - 1]; has[i] = has[i - 1]
    return Result(native=hold(nat, STEP), evidence=ev, has=has)


VARIANTS = {"F05_troika": run,
            # the second-order difference suits sinusoid-like PPG; on the impulsive SCG pulse train it boosts the
            # 2nd/3rd harmonic (gain ~ f^2). Variant without it, everything else identical:
            "F05b_troika_noTD": lambda ctx: run(ctx, td=False)}
