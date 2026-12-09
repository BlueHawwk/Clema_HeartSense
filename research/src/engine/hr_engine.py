"""HREngine - streaming, causal reference implementation of SCT-ACF v4 (person-independent, no Polar, no training).

Input : rows at 500 Hz, shape (n, 13) = [t_us, c1x,c1y,c1z, c2x,c2y,c2z, dx,dy,dz, bx,by,bz] in m/s^2.
        A sensor whose 3 axes are exactly 0.000 is "missing" (firmware marker).
Output: one record per second (after a 10 s warm-up):
        t_s, hr (bpm, NaN if no data), conf (0..1), reliable (bool), source ('scg' | 'activity'), motion, cadence, dominance

Pipeline per second (all causal; the only look-ahead is the 0.25 s matched-filter delay and 20 ms envelope smoother):
  1. 4th-order Butterworth band-pass 20-60 and 30-80 Hz on the z axis of every sensor; 0.7-4 Hz on |a| (motion).
  2. 40 ms RMS envelope, decimated to 50 Hz; matched filter (generic SCG template, chest1/chest2/device z, 20-60 Hz).
  3. 10 s window: unbiased ACF per channel -> score(T) = .5 ac(T) + .5 max(ac(2T),0) - .3 max(ac(T/2),0) on 40-200 bpm.
     F = 0.7 * mean(raw-envelope channels) + 0.3 * matched-filter score.
  4. Motion rhythm (cadence) + gated penalty (-0.7 within +-10% of 0.5/1/2 x cadence when motion > 0.3 m/s^2).
  5. Two forward HMM trackers: A (no prior) feeds a causal self-calibration (EMA 120 s of HR_A - 110 over reliable
     moving seconds); B uses prior N(110 + offset, 25) only when cadence dominance D > 0.7. Output = B.
  6. reliable = D <= 0.6 and conf >= 0.3.
Gaps > 0.1 s in t_us restart all states (like the legacy firmware/host).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import butter, sosfilt, sosfilt_zi

FS, ENV_FS, DEC = 500, 50, 10
GRID = np.arange(40.0, 201.0, 1.0)
LAB = Path(__file__).resolve().parents[2]


@dataclass
class Config:
    win_s: float = 10.0
    bands: tuple = ((20, 60), (30, 80))
    w2: float = 0.5
    wh: float = 0.3
    lam_template: float = 0.3
    cad_pen: float = 0.7
    cad_tol: float = 0.10
    cad_mult: tuple = (0.5, 1.0, 2.0)
    mot_gate: float = 0.3
    beta: float = 1.0
    sig_rest: float = 1.5
    sig_move: float = 3.0
    mix: float = 0.01
    mix_move: float = 0.01          # jump probability per second when moving (escape from wrong locks)
    prior: tuple = (90.0, 30.0)
    prior_hr: float = 110.0
    prior_sd: float = 25.0
    prior_floor: float = 0.05
    d_prior: float = 0.7
    cal_tau: float = 120.0
    cal_conf: float = 0.3
    cal_dmax: float = 0.5
    rel_dmax: float = 0.6
    rel_conf: float = 0.3
    max_gap_s: float = 0.1
    template_path: str = str(LAB / "models/best_models/scg_template_v4_generic.npy")


class _Tracker:
    def __init__(self, c: Config):
        self.c = c
        self.p = np.exp(-0.5 * ((GRID - c.prior[0]) / c.prior[1]) ** 2)
        self.p /= self.p.sum()

    def step(self, E, moving, has, extra=None):
        c = self.c
        sig = c.sig_move if moving else c.sig_rest
        a = gaussian_filter1d(self.p, sig, mode="constant")
        mix = c.mix_move if moving else c.mix
        a = (1 - mix) * a / a.sum() + mix / len(GRID)
        L = np.exp(c.beta * (E - E.max())) if has else np.ones(len(GRID))
        if extra is not None:
            L = L * extra
        a = a * L
        self.p = a / a.sum()
        i = int(np.argmax(self.p))
        return GRID[i], float(self.p[np.abs(GRID - GRID[i]) <= 3].sum())


class HREngine:
    def __init__(self, config: Config | None = None, template: np.ndarray | None = None):
        self.c = config or Config()
        self.T = np.load(self.c.template_path) if template is None else template      # (175, 3)
        self.T = self.T / (np.linalg.norm(self.T) + 1e-12)
        self.sos_b = [butter(4, b, btype="bandpass", fs=FS, output="sos") for b in self.c.bands]
        self.sos_m = butter(4, (0.7, 4.0), btype="bandpass", fs=FS, output="sos")
        self.W = int(self.c.win_s * ENV_FS)
        self.lags = np.arange(self.W)
        self.lag1 = 60.0 / GRID * ENV_FS
        self.reset()

    # ------------------------------------------------------------------ state
    def reset(self):
        self.started = False
        self.last_t = None
        self.t0 = None
        self.n = 0                                   # samples since (re)start
        self.last_val = np.zeros((4, 3))
        self.zi_b = None
        self.zi_m = None
        L = len(self.T)
        self.mf_hist = np.zeros((L - 1, 3))          # matched-filter FIR history
        self.sq_hist = np.zeros((19, 2 * 4 + 1))     # 40 ms smoother history (8 band channels + matched)
        self.env = []                                # rows of 50 Hz features (deque-like lists)
        self.envv = []                               # validity of 4 sensors
        self.low = []                                # 50 Hz motion low band (4)
        self.trA, self.trB = _Tracker(self.c), _Tracker(self.c)
        self.off, self.have_off = 0.0, False
        self.pending = np.zeros((0, 13))

    # ------------------------------------------------------------------ input
    def push(self, rows):
        """rows: (n, 13) array. Returns list of per-second dicts produced by this chunk."""
        rows = np.asarray(rows, dtype=float)
        out = []
        if len(rows) == 0:
            return out
        t = rows[:, 0]
        # split at gaps (> max_gap) or backward jumps
        if self.last_t is not None:
            dt0 = (t[0] - self.last_t) / 1e6
            if dt0 > self.c.max_gap_s or dt0 <= 0:
                self.reset()
        d = np.diff(t) / 1e6
        cuts = np.flatnonzero((d > self.c.max_gap_s) | (d <= 0)) + 1
        for k, part in enumerate(np.split(rows, cuts)):
            if k > 0:
                self.reset()
            out += self._process(part)
        return out

    def _process(self, rows):
        if self.t0 is None:
            self.t0 = rows[0, 0]
        self.last_t = rows[-1, 0]
        acc = rows[:, 1:13].reshape(-1, 4, 3)
        miss = (acc == 0).all(axis=2)                                   # (n,4)
        # sample-and-hold for missing samples (states stay continuous); validity tracked separately
        held = np.empty_like(acc)
        for s in range(4):                                               # vectorised forward fill per sensor
            idx = np.where(~miss[:, s], np.arange(len(acc)), -1)
            idx = np.maximum.accumulate(idx)
            held[:, s] = np.where((idx >= 0)[:, None], acc[np.maximum(idx, 0), s], self.last_val[s][None, :])
        self.last_val = held[-1].copy()
        z = held[:, :, 2]                                                # (n,4) z axes
        mag = np.linalg.norm(held, axis=2)                               # (n,4)
        if not self.started:
            self.zi_b = [sosfilt_zi(s)[:, :, None] * z[0][None, None, :] for s in self.sos_b]
            self.zi_m = sosfilt_zi(self.sos_m)[:, :, None] * mag[0][None, None, :]
            self.started = True
        yb = []
        for j, s in enumerate(self.sos_b):
            y, self.zi_b[j] = sosfilt(s, z, axis=0, zi=self.zi_b[j])
            yb.append(y)
        low, self.zi_m = sosfilt(self.sos_m, mag, axis=0, zi=self.zi_m)
        # matched filter (causal FIR = correlation with template, delayed by len(T)-1)
        x = np.vstack([self.mf_hist, yb[0][:, :3]])
        mf = np.zeros(len(yb[0]))
        L = len(self.T)
        for c in range(3):
            mf += np.convolve(x[:, c], self.T[::-1, c], mode="valid")
        self.mf_hist = x[-(L - 1):]
        sq = np.column_stack([yb[0] ** 2, yb[1] ** 2, mf ** 2])          # (n, 9)
        sx = np.vstack([self.sq_hist, sq])
        cs = np.cumsum(np.vstack([np.zeros((1, sx.shape[1])), sx]), axis=0)
        env = np.sqrt(np.maximum((cs[20:] - cs[:-20]) / 20.0, 0))        # causal 40 ms RMS, aligned to new samples
        self.sq_hist = sx[-19:]
        out = []
        for i in range(len(rows)):
            self.n += 1
            if self.n % DEC == 0:
                self.env.append(env[i]); self.envv.append(~miss[i]); self.low.append(low[i])
                if len(self.env) > self.W:
                    self.env.pop(0); self.envv.pop(0); self.low.pop(0)
                if len(self.env) == self.W and (self.n // DEC) % ENV_FS == 0:
                    out.append(self._estimate((rows[i, 0] - self.t0) / 1e6))
        return out

    # ------------------------------------------------------------------ per-second estimate
    def _acf_score(self, w):
        """w (W, C) -> (C, G) score; mirrors spectral_tracker/beat_template ACF scoring."""
        med = np.median(w, axis=0, keepdims=True)
        w = np.minimum(w, 3 * med + 1e-12)
        k = ENV_FS
        cs = np.cumsum(np.vstack([np.zeros((1, w.shape[1])), np.pad(w, ((k // 2, k - 1 - k // 2), (0, 0)), mode="symmetric")]), axis=0)
        d = w - (cs[k:] - cs[:-k]) / k
        F = np.fft.rfft(d, 2 * self.W, axis=0)
        ac = np.fft.irfft(F * np.conj(F), axis=0)[:self.W] / (self.W - self.lags)[:, None]
        ac = ac / (ac[0:1] + 1e-20)
        a1 = np.stack([np.interp(self.lag1, self.lags, ac[:, j], right=0.0) for j in range(ac.shape[1])])
        a2 = np.stack([np.interp(2 * self.lag1, self.lags, ac[:, j], right=0.0) for j in range(ac.shape[1])])
        ah = np.stack([np.interp(self.lag1 / 2, self.lags, ac[:, j], right=0.0) for j in range(ac.shape[1])])
        return (1 - self.c.w2) * a1 + self.c.w2 * np.maximum(a2, 0) - self.c.wh * np.maximum(ah, 0)

    def _estimate(self, t_s):
        c = self.c
        env = np.array(self.env)                                         # (W, 9)
        valid_s = np.array(self.envv).mean(axis=0) > 0.9                 # sensor valid if <10% missing in window
        ch_valid = np.concatenate([valid_s, valid_s])                    # 2 bands x 4 sensors
        S = self._acf_score(env[:, :8])                                  # (8, G)
        has = bool(ch_valid.any())
        F0 = S[ch_valid].mean(axis=0) if has else np.zeros(len(GRID))
        F1 = self._acf_score(env[:, 8:9])[0]
        F = (1 - c.lam_template) * F0 + c.lam_template * F1
        # motion level and rhythm
        lw = np.array(self.low)[:, valid_s] if valid_s.any() else np.zeros((self.W, 1))
        lw = lw - lw.mean(axis=0)
        motion = float(np.sqrt(np.mean(lw ** 2)))
        nfft = 4096
        P = (np.abs(np.fft.rfft(lw * np.hanning(self.W)[:, None], nfft, axis=0)) ** 2).sum(axis=1)
        Mspec = np.interp(GRID, np.fft.rfftfreq(nfft, 1 / ENV_FS) * 60, P)
        cad = float(GRID[np.argmax(Mspec)])
        moving = motion > c.mot_gate
        near = np.zeros(len(GRID), dtype=bool)
        for k in c.cad_mult:
            near |= np.abs(GRID - k * cad) <= c.cad_tol * k * cad
        E = F - c.cad_pen * near * moving
        on, off = (F[near].max() if near.any() else -np.inf), (F[~near].max() if (~near).any() else -np.inf)
        D = max(on, 0) / (max(on, 0) + max(off, 0) + 1e-9) if moving else 0.0
        # tracker A + causal self-calibration
        hA, cA = self.trA.step(E, moving, has)
        offset_now = self.off if self.have_off else 0.0
        if has and cA >= c.cal_conf and D <= c.cal_dmax and moving:
            r = hA - c.prior_hr
            if not self.have_off:
                self.off, self.have_off = r, True
            else:
                self.off += (r - self.off) / c.cal_tau
        extra = None
        src = "scg"
        if D > c.d_prior:
            mu = c.prior_hr + offset_now
            extra = np.exp(-0.5 * ((GRID - mu) / c.prior_sd) ** 2) + c.prior_floor
            src = "activity"
        hB, cB = self.trB.step(E, moving, has, extra)
        return dict(t_s=round(t_s, 3), hr=float(hB) if has else float("nan"), conf=cB,
                    reliable=bool(has and D <= c.rel_dmax and cB >= c.rel_conf), source=src,
                    motion=motion, cadence=cad, dominance=float(D))
