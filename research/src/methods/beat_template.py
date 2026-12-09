"""H22: self-supervised SCG beat template + matched filter (no Polar, person-specific, learned from own data).

1. Reliable windows of the base tracker (conf >= c, cadence dominance <= d) give HR h.
2. In those windows: beats = peaks of the summed z-envelope (20-60 Hz) with min distance 0.7*60/h.
3. Template = average multichannel (z of available sensors) band-passed waveform around beats, refined by
   cross-correlation alignment (2 passes).
4. Matched filter over the whole signal: sum_ch xcorr(x_ch, T_ch) -> |.| smoothed -> envelope at 50 Hz ->
   the usual ACF score (w2/wh) on the bpm grid.
Impacts have a different waveform than the SCG complex, so the matched-filter output should favour beats.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal import fftconvolve, find_peaks

from src.methods import spectral_tracker as ST

FS = ST.FS
PRE, POST = int(0.10 * FS), int(0.25 * FS)


def band_z(seg, band=(20, 60)):
    return ST._causal_band(seg.acc[:, :, 2:3], *band)[:, :, 0]          # (n,4)


def learn_template(y, t_win_end, hr, ok, win_s=10.0):
    """y (n,4) band signal; t_win_end sample indices of window ends; hr per window; ok mask of reliable windows."""
    chans = [c for c in range(4) if np.isnan(y[:, c]).mean() < 0.2]
    if not chans or ok.sum() < 3:
        return None, chans
    yz = np.nan_to_num(y[:, chans])
    env = np.sqrt(uniform_filter1d(yz ** 2, 20, axis=0)).sum(1)
    snips = []
    W = int(win_s * FS)
    for e_idx, h in zip(t_win_end[ok], hr[ok]):
        a = max(0, e_idx - W)
        seg_env = env[a:e_idx]
        pk, _ = find_peaks(seg_env, distance=int(0.7 * 60 / h * FS), prominence=np.percentile(seg_env, 75) - np.median(seg_env))
        for p in pk + a:
            if p - PRE >= 0 and p + POST < len(yz):
                snips.append(yz[p - PRE:p + POST])
    if len(snips) < 20:
        return None, chans
    S = np.array(snips)                                                   # (k, L, C)
    T = S.mean(0)
    for _ in range(2):                                                    # alignment refinement
        al = []
        for s in S:
            xc = sum(np.correlate(s[:, c], T[:, c], "full") for c in range(len(chans)))
            sh = int(np.argmax(xc)) - (len(T) - 1)
            if abs(sh) < PRE // 2:
                al.append(np.roll(s, -sh, axis=0))
        if len(al) > 10:
            T = np.mean(al, 0)
    T = T / (np.linalg.norm(T) + 1e-12)
    return T, chans


def matched_envelope(y, T, chans):
    yz = np.nan_to_num(y[:, chans])
    out = np.zeros(len(yz))
    for c in range(len(chans)):
        out += fftconvolve(yz[:, c], T[::-1, c], mode="same")
    e = np.sqrt(uniform_filter1d(out ** 2, 20))
    return e[:: int(FS / ST.ENV_FS)]


def acf_scores(env50, n_windows, win_s=10.0, hop_s=1.0):
    W, H = int(win_s * ST.ENV_FS), int(hop_s * ST.ENV_FS)
    lags = np.arange(W)
    lag1 = 60.0 / ST.GRID * ST.ENV_FS
    A1, A2, AH = [], [], []
    for k in range(n_windows):
        w = env50[k * H:k * H + W]
        if len(w) < W:
            w = np.pad(w, (0, W - len(w)), mode="edge")
        med = np.median(w)
        w = np.minimum(w, 3 * med + 1e-12)
        d = w - uniform_filter1d(w, int(ST.ENV_FS), mode="reflect")
        F = np.fft.rfft(d, 2 * W)
        ac = np.fft.irfft(F * np.conj(F))[:W] / (W - lags)
        ac /= ac[0] + 1e-20
        A1.append(np.interp(lag1, lags, ac)); A2.append(np.interp(2 * lag1, lags, ac, right=0)); AH.append(np.interp(lag1 / 2, lags, ac))
    A1, A2, AH = map(np.array, (A1, A2, AH))
    return 0.5 * A1 + 0.5 * np.maximum(A2, 0) - 0.3 * np.maximum(AH, 0)
