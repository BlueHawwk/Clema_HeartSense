"""Benchmark feature cache (iteration 4): many envelope types / bands / axes at 50 Hz per segment.

Channel groups (all float32, (m, C), NaN = sensor missing):
  rms_b{20,30}   RMS 40 ms envelope, z axes of 4 sensors, bands 20-60 / 30-80 (v4 raw evidence)
  teo_b*, hil_b*, sha_b*, hom_b*   Teager-Kaiser, Hilbert, Shannon-energy, homomorphic envelopes (same bands/axes)
  fb             filterbank RMS envelopes, 8 bands x z of chest1, chest2, device (24 ch)
  xy             RMS 20-60 on x and y axes of 4 sensors (8 ch)
  mf             matched-filter envelope (generic template excluding the recording's own session) (1 ch)
  low            0.7-4 Hz |a| motion band (4 ch)
Causality: band filters are causal; Hilbert/homomorphic use a whole-segment FFT (research approximation, a causal
FIR Hilbert would be needed on a device); Shannon normalisation uses a running 5 s max (causal).
"""
from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
from scipy.ndimage import uniform_filter1d, maximum_filter1d
from scipy.signal import butter, sosfilt, hilbert

from src.methods import spectral_tracker as ST

LAB = Path(__file__).resolve().parents[2]
CACHE = LAB / "data/processed/bench"
FS, DEC = 500, 10
FB = [(10, 20), (15, 30), (20, 40), (30, 60), (40, 80), (60, 120), (80, 160), (120, 240)]


def _band(x, lo, hi):
    return ST._causal_band(x[:, :, None], lo, hi)[:, :, 0] if x.ndim == 2 else ST._causal_band(x, lo, hi)


def _smooth_dec(e, nan):
    e = uniform_filter1d(np.where(nan, 0, e), 20, axis=0)
    e[nan] = np.nan
    return e[::DEC].astype(np.float32)


def envs(y):
    """y (n, C) band signal with NaN -> dict of 5 envelope types at 50 Hz."""
    nan = np.isnan(y)
    y0 = np.nan_to_num(y)
    out = {"rms": np.sqrt(np.maximum(_smooth_dec(y0 ** 2, nan), 0))}
    te = np.zeros_like(y0)
    te[1:-1] = np.abs(y0[1:-1] ** 2 - y0[:-2] * y0[2:])
    out["teo"] = np.sqrt(np.maximum(_smooth_dec(te, nan), 0))
    ha = np.abs(hilbert(y0, axis=0))
    out["hil"] = _smooth_dec(ha, nan)
    scale = maximum_filter1d(np.abs(y0), int(5 * FS), axis=0, origin=int(2.5 * FS) - 1) + 1e-9   # past 5 s max
    xn = np.clip(y0 / scale, -1, 1)
    out["sha"] = _smooth_dec(-(xn ** 2) * np.log(xn ** 2 + 1e-12), nan)
    lp = butter(1, 8, fs=FS, output="sos")
    out["hom"] = _smooth_dec(np.exp(sosfilt(lp, np.log(ha + 1e-9), axis=0)), nan)
    return out


def build(seg, template):
    acc = seg.acc
    z = acc[:, :, 2]
    res = {}
    for name, (lo, hi) in (("b20", (20, 60)), ("b30", (30, 80))):
        y = _band(z, lo, hi)
        for k, v in envs(y).items():
            res[f"{k}_{name}"] = v
        if name == "b20":
            y20 = y
    fb = []
    for lo, hi in FB:
        y = _band(z[:, :3], lo, hi)
        fb.append(envs(y)["rms"])
    res["fb"] = np.concatenate(fb, axis=1)                   # (m, 8*3) band-major
    xy = [_band(acc[:, :, a], 20, 60) for a in (0, 1)]
    res["xy"] = np.concatenate([envs(v)["rms"] for v in xy], axis=1)
    # matched filter on chest1, chest2, device z (20-60)
    from scipy.signal import fftconvolve
    yz = np.nan_to_num(y20[:, :3])
    mf = sum(fftconvolve(yz[:, c], template[::-1, c], mode="same") for c in range(3))
    res["mf"] = np.sqrt(np.maximum(uniform_filter1d(mf ** 2, 20), 0))[::DEC, None].astype(np.float32)
    mag = np.linalg.norm(acc, axis=2)
    res["low"] = _band(mag, 0.7, 4.0)[::DEC].astype(np.float32)
    res["polar"] = seg.polar[::DEC].astype(np.float32)
    res["activity"] = seg.activity[::DEC]
    res["t"] = seg.t[::DEC]
    res.update(seg_id=seg.seg_id, rec_id=seg.rec_id, session=seg.session)
    return res


def path(seg_id):
    return CACHE / f"{seg_id}.pkl"


def load(seg_id):
    return pickle.load(open(path(seg_id), "rb"))
