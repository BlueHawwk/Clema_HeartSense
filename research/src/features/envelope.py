"""Reusable signal blocks: band-pass, envelopes, envelope spectra, cadence."""
from __future__ import annotations

import numpy as np
from scipy.signal import butter, sosfilt, sosfiltfilt

from src.data.loader import fill_short_gaps

FS = 500.0


def bandpass(x, lo, hi, fs=FS, order=4, causal=False):
    """x (n, ...) with NaN allowed: short gaps interpolated, long gaps -> 0 then restored as NaN."""
    x = fill_short_gaps(x, 25)
    nan = np.isnan(x)
    x0 = np.where(nan, 0.0, x)
    # remove per-channel offset (gravity) before filtering to avoid edge transients at NaN boundaries
    if nan.any():
        mean = np.nanmean(np.where(nan, np.nan, x), axis=0)
        x0 = np.where(nan, 0.0, x - np.nan_to_num(mean))
    sos = butter(order, (lo, hi), btype="bandpass", fs=fs, output="sos")
    y = sosfilt(sos, x0, axis=0) if causal else sosfiltfilt(sos, x0, axis=0)
    y[nan] = np.nan
    return y


def envelope(y, fs=FS, smooth_s=0.04, out_fs=50.0, kind="rms"):
    """Energy envelope of band-passed signal y (n, ...), decimated to out_fs. kind: rms | sq | teo"""
    from scipy.ndimage import uniform_filter1d
    if kind == "teo":
        e = np.empty_like(y)
        e[1:-1] = y[1:-1] ** 2 - y[:-2] * y[2:]
        e[0], e[-1] = e[1], e[-2]
        e = np.abs(e)
    else:
        e = y ** 2
    nan = np.isnan(e)
    e = uniform_filter1d(np.where(nan, 0.0, e), max(1, int(smooth_s * fs)), axis=0)
    if kind == "rms":
        e = np.sqrt(e)
    e[nan] = np.nan
    step = int(round(fs / out_fs))
    return e[::step]


def window_spectrum(env_win, fs_env=50.0, nfft=4096, fmin=0.5, fmax=3.6, robust=True):
    """env_win (m, c): per channel normalised power spectrum of the envelope in [fmin,fmax] Hz.
    Returns freqs_bpm (k,), P (k, c) with NaN columns for channels with missing data."""
    w = env_win.copy()
    bad = np.isnan(w).any(axis=0)
    w = np.nan_to_num(w)
    if robust:  # cap single bursts (footstep impacts) at 3x median, like legacy
        med = np.median(w, axis=0, keepdims=True) + 1e-12
        w = np.minimum(w, 3 * med)
    w = w - w.mean(axis=0, keepdims=True)
    w *= np.hanning(len(w))[:, None]
    F = np.abs(np.fft.rfft(w, nfft, axis=0)) ** 2
    f = np.fft.rfftfreq(nfft, 1 / fs_env)
    sel = (f >= fmin) & (f <= fmax)
    P = F[sel]
    P = P / (P.sum(axis=0, keepdims=True) + 1e-20)
    P[:, bad] = np.nan
    return f[sel] * 60.0, P


def cadence(low_win, fs=50.0, nfft=4096):
    """Step-rate (per minute) and peak strength from low-band acceleration window (m, c) - e.g. 0.7-4 Hz magnitude."""
    w = np.nan_to_num(low_win)
    w = w - w.mean(axis=0, keepdims=True)
    F = (np.abs(np.fft.rfft(w * np.hanning(len(w))[:, None], nfft, axis=0)) ** 2).sum(axis=1)
    f = np.fft.rfftfreq(nfft, 1 / fs)
    sel = (f >= 0.7) & (f <= 3.5)
    Fs, fs_ = F[sel], f[sel]
    k = int(np.argmax(Fs))
    strength = float(Fs[k] / (Fs.sum() + 1e-20))
    return float(fs_[k] * 60), strength, float(np.sqrt(np.sum(w ** 2) / len(w)))
