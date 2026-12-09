"""Streaming (causal) heart-rate estimator for the 4-accelerometer vest - algorithm v6.1.

Same algorithm as the research batch implementation (research/src/bench/v61.py = v6 "H3" + a shorter window after a
change of motion): person-independent, no reference strap, no training on the wearer. Verified against the batch
version (research/experiments/runners/verify_live_v6.py).

Input : rows at 500 Hz, shape (n, 13) = [t_us, c1x,c1y,c1z, c2x,c2y,c2z, dx,dy,dz, bx,by,bz] in m/s^2, exactly what
        firmware/esp32_4_sensors prints. A sensor whose 3 axes are exactly 0.000 is "missing".
Output: one dict per second after a 10 s warm-up:
        t_s, hr (bpm, NaN = no data), conf (0..1), reliable (bool), source ('scg' | 'activity'),
        motion (m/s^2), cadence (raw motion-spectrum peak, /min), dominance, best_channel, quality, sensors_ok,
        activity, steps_per_min, tilt_deg, posture_calibrated (see activity.py)

Per second, on the last 10 s:
  1. z axis of chest-1, chest-2, chest-3: band-pass 20-60 and 30-80 Hz, 8-band filterbank (10-240 Hz), 40 ms RMS
     envelopes at 50 Hz, plus a matched filter with a generic heartbeat template. |a| 0.7-4 Hz = motion.
     The back sensor is not used (it adds no information, see docs/results.md).
  2. Per channel: unbiased autocorrelation score for every HR 40..200 bpm.
  3. SQI switching: take the ONE channel with the highest peak away from the step rhythm (0.5x/1x/2x cadence);
     at rest from 31 channels, when moving (motion > 0.3 m/s^2) from the 7 broadband channels.
     For 10 s after a change of motion (2 s motion level changes by more than e^1 within 3 s) steps 2-3 use the last
     8 s instead of 10 s, so the estimate follows the fast heart-rate change after a stop or a start (v6.1).
  4. Step-rhythm penalty, HMM tracker; a second tracker with a weak activity prior only when steps dominate.
  5. reliable = dominance <= 0.6 and conf >= 0.35.
A hole > 0.1 s in t_us restarts the estimator (10 s warm-up again). Lost lines (< 0.1 s) are filled as missing samples.
The ESP32 t_us wrap-around (2^32 us, ~71 min) is handled.
"""
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import butter, sosfilt, sosfilt_zi

from .activity import ActivityTracker

FS, ENV_FS, DEC = 500, 50, 10
W, HOP = 500, 50                                  # 10 s window, 1 s hop (in 50 Hz samples)
W_SHORT = 400                                     # 8 s window used right after a change of motion (v6.1)
CP = dict(thr=1.0, lag=3, dur=10, floor=0.05, n=100)   # change-point on the 2 s (100 samples) motion level
G = np.arange(40.0, 201.0, 1.0)
LAG1 = 60.0 / G * ENV_FS
FB = [(10, 20), (15, 30), (20, 40), (30, 60), (40, 80), (60, 120), (80, 160), (120, 240)]
SENS = ("chest-1", "chest-2", "chest-3", "back")      # CSV column groups c1, c2, d, b
CH_NAMES = ([f"{s} 20-60Hz" for s in SENS[:3]] + [f"{s} 30-80Hz" for s in SENS[:3]] + ["matched filter"] +
            [f"{s} {lo}-{hi}Hz" for (lo, hi) in FB for s in SENS[:3]])
POOL_MOVE = list(range(7))                        # z 20-60, z 30-80 (c1, c2, dev) + matched filter
POOL_REST = list(range(31))                       # + 24 filterbank channels
P = dict(cad_pen=0.7, cad_tol=0.1, mot=0.3, beta=1.0, sr=1.5, sm=3.0, mix=0.01, prior=(90.0, 30.0),
         phr=110.0, psd=25.0, pfloor=0.05, dpr=0.7, tau=120.0, cconf=0.3, cdmax=0.5, rel_d=0.6, rel_c=0.35, max_gap_s=0.1)
HERE = Path(__file__).resolve().parent


# ---------------------------------------------------------------- window maths (identical to the batch code)
def _prep(w):
    valid = np.isnan(w).mean(axis=0) < 0.1
    with warnings.catch_warnings():                       # a missing sensor gives all-NaN columns
        warnings.simplefilter("ignore", RuntimeWarning)
        med = np.nanmedian(w, axis=0, keepdims=True) if np.isfinite(w).any() else np.zeros((1, w.shape[1]))
    med = np.where(np.isnan(med), 0, med)
    w = np.where(np.isnan(w), med, w)
    w = np.minimum(w, 3 * med + 1e-12)
    k = ENV_FS
    cs = np.cumsum(np.vstack([np.zeros((1, w.shape[1])), np.pad(w, ((k // 2, k - 1 - k // 2), (0, 0)), mode="symmetric")]), axis=0)
    return w - (cs[k:] - cs[:-k]) / k, valid


def _at(ac, L):
    lags = np.arange(len(ac))
    return np.stack([np.interp(L, lags, ac[:, j], right=0.0) for j in range(ac.shape[1])])


def _acf_score(d, w2=0.5, wh=0.3):
    n = len(d)
    F = np.fft.rfft(d, 2 * n, axis=0)
    ac = np.fft.irfft(F * np.conj(F), axis=0)[:n] / (n - np.arange(n))[:, None]
    ac = ac / (ac[0:1] + 1e-20)
    return (1 - w2) * _at(ac, LAG1) + w2 * np.maximum(_at(ac, 2 * LAG1), 0) - wh * np.maximum(_at(ac, LAG1 / 2), 0)


def _motion(low):
    v = ~np.isnan(low).any(axis=0)
    lw = np.nan_to_num(low[:, v]) if v.any() else np.zeros((W, 1))
    lw = lw - lw.mean(axis=0)
    nfft = 4096
    Pw = (np.abs(np.fft.rfft(lw * np.hanning(W)[:, None], nfft, axis=0)) ** 2).sum(axis=1)
    Ms = np.interp(G, np.fft.rfftfreq(nfft, 1 / ENV_FS) * 60, Pw)
    return float(np.sqrt(np.mean(lw ** 2))), Ms / (Ms.max() + 1e-30)


class _Tracker:
    def __init__(self):
        a = np.exp(-0.5 * ((G - P["prior"][0]) / P["prior"][1]) ** 2)
        self.a = a / a.sum()

    def step(self, E, moving, has, extra=None):
        b = gaussian_filter1d(self.a, P["sm"] if moving else P["sr"], mode="constant")
        b = (1 - P["mix"]) * b / b.sum() + P["mix"] / len(G)
        L = np.exp(P["beta"] * (E - E.max())) if has else np.ones(len(G))
        if extra is not None:
            L = L * extra
        a = b * L
        self.a = a / a.sum()
        i = int(np.argmax(self.a))
        return float(G[i]), float(self.a[np.abs(G - G[i]) <= 3].sum())


# ---------------------------------------------------------------- engine
class HRv6Engine:
    def __init__(self, template=None):
        T = np.load(HERE / "scg_template.npy") if template is None else np.asarray(template, float)
        self.T = T / (np.linalg.norm(T) + 1e-12)
        self.sos20 = butter(4, (20, 60), btype="bandpass", fs=FS, output="sos")
        self.sos30 = butter(4, (30, 80), btype="bandpass", fs=FS, output="sos")
        self.sosfb = [butter(4, b, btype="bandpass", fs=FS, output="sos") for b in FB]
        self.sosm = butter(4, (0.7, 4.0), btype="bandpass", fs=FS, output="sos")
        self.last_t = None
        self.t_first = None                            # t_s in the output = seconds since the very first sample
        self.wrap = 0
        self.activity = ActivityTracker()             # survives restarts (keeps the learned upright posture)
        self.reset()

    def reset(self):
        self.started = False
        self.t0 = None
        self.n = 0
        self.last_val = np.zeros((4, 3))
        self.mf_hist = np.zeros((len(self.T) - 1, 3))
        self.sq_hist = np.zeros((19, 31))
        self.env = np.zeros((0, 31))
        self.low = np.zeros((0, 3))
        self.grav = np.zeros((0, 3, 3))
        self.trA, self.trB = _Tracker(), _Tracker()
        self.fm_hist = []                              # fast motion level of the last seconds (change-point)
        self.k, self.boost_until = -1, -1
        self.off, self.have_off = 0.0, False
        self.restarts = getattr(self, "restarts", -1) + 1

    @property
    def warmup_left_s(self):
        return max(0.0, (W - len(self.env)) / ENV_FS)

    # ------------------------------------------------------------ input
    def push(self, rows):
        rows = np.array(rows, dtype=float, ndmin=2)
        if rows.size == 0:
            return []
        t = rows[:, 0] + self.wrap
        if self.last_t is not None and t[0] < self.last_t - 2 ** 31:        # ESP32 micros() wrapped around
            self.wrap += 2 ** 32; t = t + 2 ** 32
        d = np.diff(t)
        w = np.flatnonzero(d < -2 ** 31)
        for i in w:                                                       # wrap inside the chunk
            t[i + 1:] += 2 ** 32; self.wrap += 2 ** 32
        rows = rows.copy(); rows[:, 0] = t
        out = []
        if self.last_t is not None:
            dt0 = (t[0] - self.last_t) / 1e6
            if dt0 > P["max_gap_s"] or dt0 <= 0:
                self.reset()
        cuts = np.flatnonzero((np.diff(t) / 1e6 > P["max_gap_s"]) | (np.diff(t) <= 0)) + 1
        for k, part in enumerate(np.split(rows, cuts)):
            if k > 0:
                self.reset()
            out += self._process(part)
        return out

    def _filt(self, key, sos, x):
        if key not in self.zi:
            self.zi[key] = sosfilt_zi(sos)[:, :, None] * x[0][None, None, :]
        y, self.zi[key] = sosfilt(sos, x, axis=0, zi=self.zi[key])
        return y

    def _grid(self, rows):
        """put rows on the 2 ms grid; short holes (lost lines) become 'all sensors missing' rows, duplicates dropped"""
        fresh = self.t0 is None
        base = rows[0, 0] if fresh else self.last_t
        k = np.round((rows[:, 0] - base) / (1e6 / FS)).astype(np.int64)
        keep = (k >= 0) if fresh else (k >= 1)
        keep[1:] &= k[1:] > np.maximum.accumulate(k)[:-1]
        rows, k = rows[keep], k[keep]
        if len(rows) == 0:
            return rows
        first = 0 if fresh else 1
        g = np.zeros((k[-1] - first + 1, 13))
        g[:, 0] = base + np.arange(first, k[-1] + 1) * (1e6 / FS)
        g[k - first, 1:] = rows[:, 1:13]
        return g

    def _process(self, rows):
        rows = self._grid(rows)
        if len(rows) == 0:
            return []
        if self.t0 is None:
            self.t0 = rows[0, 0]
        if self.t_first is None:
            self.t_first = rows[0, 0]
        self.last_t = rows[-1, 0]
        acc = rows[:, 1:13].reshape(-1, 4, 3)
        miss = (acc == 0).all(axis=2)
        held = np.empty_like(acc)
        for s in range(4):
            idx = np.maximum.accumulate(np.where(~miss[:, s], np.arange(len(acc)), -1))
            held[:, s] = np.where((idx >= 0)[:, None], acc[np.maximum(idx, 0), s], self.last_val[s][None, :])
        self.last_val = held[-1].copy()
        if not self.started:
            self.zi = {}
            self.started = True
        z = held[:, :3, 2]
        y20 = self._filt("b20", self.sos20, z)
        y30 = self._filt("b30", self.sos30, z)
        yfb = [self._filt(f"fb{j}", s, z) for j, s in enumerate(self.sosfb)]
        low = self._filt("low", self.sosm, np.linalg.norm(held[:, :3], axis=2))
        x = np.vstack([self.mf_hist, y20])                               # matched filter (causal FIR)
        mf = sum(np.convolve(x[:, c], self.T[::-1, c], mode="valid") for c in range(3))
        self.mf_hist = x[-(len(self.T) - 1):]
        sq = np.column_stack([y20 ** 2, y30 ** 2, mf[:, None] ** 2] + [y ** 2 for y in yfb])      # (n, 31)
        sx = np.vstack([self.sq_hist, sq])
        cs = np.cumsum(np.vstack([np.zeros((1, 31)), sx]), axis=0)
        env = np.sqrt(np.maximum((cs[20:] - cs[:-20]) / 20.0, 0))         # causal 40 ms RMS
        self.sq_hist = sx[-19:]
        m3 = miss[:, :3]
        envmask = np.column_stack([m3, m3, m3.any(1)[:, None]] + [m3] * 8)
        env = np.where(envmask, np.nan, env)
        low = np.where(m3, np.nan, low)
        grav = np.where(m3[:, :, None], np.nan, acc[:, :3])               # raw chest vectors for posture
        sel = np.flatnonzero((self.n + np.arange(len(rows))) % DEC == 0)  # decimation phase as in the batch code
        self.n += len(rows)
        out = []
        for i in sel:
            self.env = np.vstack([self.env[-(W - 1):], env[i]])
            self.low = np.vstack([self.low[-(W - 1):], low[i]])
            self.grav = np.concatenate([self.grav[-(W - 1):], grav[i][None]])
            if len(self.env) == W and ((self.n - len(rows) + i) // DEC + 1) % HOP == 0:
                out.append(self._estimate((rows[i, 0] - self.t_first) / 1e6 + DEC / FS, miss[i]))
        return out

    # ------------------------------------------------------------ one second
    def _estimate(self, t_s, miss_now):
        mot, Ms = _motion(self.low)
        lw = np.nan_to_num(self.low[-CP["n"]:])
        self.fm_hist.append(float(np.log(np.sqrt((lw ** 2).mean(0).mean()) + CP["floor"])))
        self.fm_hist = self.fm_hist[-(CP["lag"] + 1):]
        self.k += 1
        if len(self.fm_hist) > CP["lag"] and abs(self.fm_hist[-1] - self.fm_hist[0]) > CP["thr"]:
            self.boost_until = self.k + CP["dur"]
        short = self.k <= self.boost_until
        cad = float(G[np.argmax(Ms)])
        moving = mot > P["mot"]
        near = np.zeros(len(G), bool)
        for k in (0.5, 1.0, 2.0):
            near |= np.abs(G - k * cad) <= P["cad_tol"] * k * cad
        near_g = near & moving
        pool = POOL_MOVE if moving else POOL_REST
        d, valid = _prep(self.env[-W_SHORT:, pool] if short else self.env[:, pool])
        S = _acf_score(d)                                                    # (C, G)
        per = np.where(valid[:, None], S, np.nan)
        q = np.where(near_g[None, :], -np.inf, np.nan_to_num(per, nan=-np.inf)).max(1)
        b = int(np.argmax(q))
        F = np.nan_to_num(per[b])
        has = bool((np.isnan(self.env).mean(0) < 0.1).any())           # any valid channel (union of both pools)
        E = F - P["cad_pen"] * near_g
        on = F[near].max() if near.any() else -np.inf
        off = F[~near].max() if (~near).any() else -np.inf
        D = max(on, 0) / (max(on, 0) + max(off, 0) + 1e-9) if moving else 0.0
        hA, cA = self.trA.step(E, moving, has)
        off_now = self.off if self.have_off else 0.0
        if cA >= P["cconf"] and D <= P["cdmax"] and moving:
            r = hA - P["phr"]
            self.off, self.have_off = (r, True) if not self.have_off else (self.off + (r - self.off) / P["tau"], True)
        extra, src = None, "scg"
        if D > P["dpr"]:
            extra = np.exp(-0.5 * ((G - (P["phr"] + off_now)) / P["psd"]) ** 2) + P["pfloor"]
            src = "activity"
        hB, cB = self.trB.step(E, moving, has, extra)
        ok = np.isnan(self.env[:, :3]).mean(0) < 0.1
        with np.errstate(invalid="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            gmean = np.nanmean(np.where(np.isnan(self.grav).mean(0, keepdims=True) < 0.5, self.grav, np.nan), axis=0)
        act = self.activity.update(mot, Ms, gmean)
        return dict(**act, **dict(t_s=round(t_s, 3), hr=hB if has else float("nan"), conf=cB,
                    reliable=bool(has and D <= P["rel_d"] and cB >= P["rel_c"]), source=src, motion=mot,
                    cadence=cad, dominance=float(D), best_channel=CH_NAMES[pool[b]] if has else "-",
                    quality=float(q[b]) if np.isfinite(q[b]) else float("nan"),
                    short_window=bool(short),
                    sensors_ok=[bool(ok[0]), bool(ok[1]), bool(ok[2]), not bool(miss_now[3])]))
