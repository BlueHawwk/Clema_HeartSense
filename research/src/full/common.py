"""Shared harness for the full implementations.

A Ctx holds, for one continuous segment, both the raw 500 Hz signals (loader Segment) and the 50 Hz benchmark cache
(src/bench/features.py), plus the window grid used by every estimator in this project: 10 s windows ending every 1 s,
the same end times as v6 (core.win_times). Methods with their own window/step (e.g. 8 s / 2 s for the PPG family) use
windows ENDING at the same times, and their output is held until their next step (no look-ahead).

Result: native  (nw,) heart rate produced by the method's OWN complete pipeline (own tracker if the paper has one,
                otherwise per-window argmax as published), NaN = no output
        evidence (nw, G) the method's periodicity/spectral map on the 40..200 bpm grid, to be fed to the SAME decision
                tail as v4/v6 (core.tail) -> isolates the value of the representation from the tracker
        has     (nw,) bool, data available
"""
from __future__ import annotations

import pickle
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfilt

from src.bench import core as C
from src.bench import features as BF
from src.data.loader import fill_short_gaps, load_recording

LAB = Path(__file__).resolve().parents[2]
G = C.G
FS, ENV_FS, DEC = 500, 50, 10
CHEST = (0, 1, 2)                      # chest-1, chest-2, chest-3 (device); the back sensor is not used (see E22/E43)


@dataclass
class Result:
    native: np.ndarray | None
    evidence: np.ndarray | None
    has: np.ndarray
    conf: np.ndarray | None = None      # optional native confidence


def bandpass(x, lo, hi, fs, order=4):
    """Causal Butterworth band-pass along axis 0 (zero initial state)."""
    sos = butter(order, (lo, hi), btype="bandpass", fs=fs, output="sos")
    return sosfilt(sos, x, axis=0)


def zscore_map(S):
    """Map an arbitrary per-window score on the grid to ACF-score-like units: 0.15 * z-score over the grid.
    Keeps the peakiness (a sharp peak -> large value) so the tail's likelihood stays informative."""
    S = np.asarray(S, float)
    mu = np.nanmean(S, axis=-1, keepdims=True)
    sd = np.nanstd(S, axis=-1, keepdims=True)
    return np.nan_to_num(0.15 * (S - mu) / (sd + 1e-12))


def to_grid(f_bpm, values):
    """Interpolate a spectrum given on frequencies f_bpm onto the 40..200 bpm grid."""
    return np.interp(G, f_bpm, values, left=0.0, right=0.0)


def hold(x, every):
    """Hold the value computed at windows 0, every, 2*every ... until the next computation."""
    x = np.asarray(x, float).copy()
    for i in range(len(x)):
        if i % every:
            x[i] = x[i - 1]
    return x


class Ctx:
    def __init__(self, seg_id: str):
        self.c = pickle.load(open(BF.path(seg_id), "rb"))
        rec = self.c["rec_id"]
        self.seg = next(s for s in load_recording(rec) if s.seg_id == seg_id)
        self.starts = C.win_starts(self.c)
        self.nw = len(self.starts)
        self.end_env = self.starts + C.W                     # exclusive end index in the 50 Hz cache
        self.end_raw = np.minimum(self.end_env * DEC, len(self.seg.t))
        cm = dict(self.c); cm["low"] = self.c["low"][:, :3]
        self.mot, self.Ms = C.motion_feats(cm)              # identical to v6's motion features
        self.cad = G[np.argmax(self.Ms, axis=1)]
        self.moving = self.mot > 0.3
        self.cache = {}

    # ---------------- raw 500 Hz signals
    @cached_property
    def z_raw(self):
        """(n, 3) chest z axes, short gaps interpolated, remaining NaN kept (missing sensor)."""
        return fill_short_gaps(self.seg.acc[:, CHEST, 2], 25)

    def z_band(self, lo, hi):
        key = ("zb", lo, hi)
        if key not in self.cache:
            x = self.z_raw
            nan = np.isnan(x)
            med = np.nan_to_num(np.nanmedian(x, axis=0))
            y = bandpass(np.where(nan, med, x) - med, lo, hi, FS)
            y[nan] = np.nan
            self.cache[key] = y
        return self.cache[key]

    def raw_win(self, X, i, seconds=10.0):
        """Raw (500 Hz) window of `seconds` ending at the end of window i -> (data with NaN->0, valid per column)."""
        b = self.end_raw[i]; a = max(0, b - int(seconds * FS))
        w = X[a:b]
        valid = np.isnan(w).mean(axis=0) < 0.1 if len(w) else np.zeros(X.shape[1], bool)
        return np.nan_to_num(w), valid

    # ---------------- 50 Hz signals
    def env_win(self, X, i, seconds=10.0):
        b = self.end_env[i]; a = max(0, b - int(seconds * ENV_FS))
        w = X[a:b]
        return w, np.isnan(w).mean(axis=0) < 0.1

    @cached_property
    def acc3(self):
        """(m, 3, 3) at 50 Hz: x,y,z of chest-1..3 band-passed 0.4-5 Hz (accelerometer reference of the PPG methods)."""
        x = fill_short_gaps(self.seg.acc[:, CHEST, :].reshape(len(self.seg.t), -1), 25)
        nan = np.isnan(x)
        y = bandpass(np.nan_to_num(x - np.nanmedian(x, axis=0)), 0.4, 5.0, FS)
        y[nan] = np.nan
        return y[::DEC].reshape(-1, 3, 3)

    def acc_ref_win(self, i, seconds):
        """3-axis accelerometer reference for window i from the first chest sensor with data."""
        A = self.acc3
        b = self.end_env[i]; a = max(0, b - int(seconds * ENV_FS))
        for s in range(3):
            w = A[a:b, s, :]
            if np.isnan(w).mean() < 0.1:
                return np.nan_to_num(w), True
        return np.zeros((b - a, 3)), False

    @cached_property
    def ppg(self):
        """'PPG analogue' for the PPG-family methods: mean of the z-scored 20-60 Hz z envelopes of the chest sensors
        (the cardiac pulse train at 50 Hz). NaN where no chest sensor has data."""
        E = self.c["rms_b20"][:, :3].astype(float)
        z = (E - np.nanmean(E, 0)) / (np.nanstd(E, 0) + 1e-12)
        out = np.nanmean(z, axis=1) if np.isfinite(z).any() else np.full(len(E), np.nan)
        return out

    def near_cadence(self, tol=0.1):
        near = np.zeros((self.nw, len(G)), bool)
        for k in (0.5, 1.0, 2.0):
            near |= np.abs(G[None] - k * self.cad[:, None]) <= tol * k * self.cad[:, None]
        return near & self.moving[:, None]


def frames(ctx: Ctx, res: Result):
    """-> (native frame or None, tail frame or None) in the standard evaluation format."""
    nat = tail = None
    if res.native is not None:
        conf = res.conf if res.conf is not None else np.full(ctx.nw, np.nan)
        nat = C.frame(ctx.c, np.where(res.has, res.native, np.nan), conf, None)
    if res.evidence is not None:
        hr, conf, D = C.tail(np.nan_to_num(res.evidence), res.has, ctx.mot, ctx.Ms)
        tail = C.frame(ctx.c, np.where(res.has, hr, np.nan), conf, D)
    return nat, tail


def segment_ids():
    return sorted(p.stem for p in BF.CACHE.glob("*.pkl"))


# ---------------- helpers for envelope-domain methods
def env_windows(ctx: Ctx, key="rms_b20", seconds=10.0):
    """Chest envelope windows: (nw, C=3, n) z-scored per window (NaN -> 0) and valid (nw, 3)."""
    X = ctx.c[key][:, :3].astype(float)
    n = int(seconds * ENV_FS)
    out = np.zeros((ctx.nw, 3, n)); val = np.zeros((ctx.nw, 3), bool)
    for i in range(ctx.nw):
        b = ctx.end_env[i]; a = b - n
        if a < 0:
            continue
        w = X[a:b]
        v = np.isnan(w).mean(0) < 0.1
        w = np.nan_to_num(w - np.nanmean(w, 0))
        sd = w.std(0)
        val[i] = v & (sd > 0)
        out[i] = (w / (sd + 1e-12)).T
    return out, val


def lag_to_grid(score_by_lag, fs=ENV_FS):
    """Map a function of integer lag (index = lag in samples, at fs) to the bpm grid by linear interpolation."""
    lags = 60.0 / G * fs
    return np.interp(lags, np.arange(len(score_by_lag)), score_by_lag)


def fuse_channels(per, val, how="mean"):
    """per (nw, C, G), val (nw, C) -> (nw, G), has (nw,)"""
    w = val[:, :, None].astype(float)
    has = val.any(1)
    if how == "mean":
        F = (per * w).sum(1) / np.maximum(w.sum(1), 1)
    else:
        raise ValueError(how)
    return F, has


def argmax_bpm(S):
    """Per-window argmax on the grid; NaN when the map is flat/zero."""
    S = np.asarray(S)
    out = G[np.argmax(S, axis=1)].astype(float)
    out[~np.isfinite(S).all(1) | (np.ptp(S, axis=1) == 0)] = np.nan
    return out


def envelope_outputs(Wn, val):
    """Wn (nw, C, n) envelope windows (any scale), val (nw, C).
    evidence = v6-style ACF score (core.prep + core.acf_score) averaged over valid channels;
    native   = argmax in 40-200 bpm of the summed envelope spectrum (the classic 'envelope spectrum' read-out)."""
    nw, Cn, n = Wn.shape
    F = np.zeros((nw, len(G))); has = val.any(1)
    nat = np.full(nw, np.nan)
    f = np.fft.rfftfreq(4096, 1 / ENV_FS) * 60
    hann = np.hanning(n)
    for i in range(nw):
        if not has[i]:
            continue
        d, _ = C.prep(Wn[i, val[i]].T)
        F[i] = C.acf_score(d).mean(0)
        P = (np.abs(np.fft.rfft(d * hann[:, None], 4096, axis=0)) ** 2).sum(1)
        nat[i] = G[np.argmax(np.interp(G, f, P))]
    return F, has, nat
