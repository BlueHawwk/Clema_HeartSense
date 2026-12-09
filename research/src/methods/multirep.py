"""Multiple periodicity representations of the SCG envelope on the bpm grid (z axes, bands 10-30/20-60/30-80).
All are data-free (no training) -> person-independent.
  acf   : unbiased normalised ACF score (legacy-style, + w2/wh in the tracker)
  yin   : 1 - CMNDF (de Cheveigne & Kawahara 2002)
  amdf  : 1 - AMDF / mean(AMDF)
  cep   : real cepstrum of the envelope (z-scored over the lag range)
  lhs   : log-harmonic-sum of the envelope spectrum, harmonics 1..4 (Hermes-like subharmonic summation)
Each stored as (nw, nb, 4 sensors, G) float32.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import uniform_filter1d

from src.methods import spectral_tracker as ST

G = ST.GRID
ENV_FS = ST.ENV_FS
BANDS_IDX = (1, 2, 3)


def _env(seg):
    step = int(ST.FS / ENV_FS)
    out = []
    for bi in BANDS_IDX:
        y = ST._causal_band(seg.acc[:, :, 2:3], *ST.BANDS[bi])[:, :, 0]          # z axes (n,4)
        nan = np.isnan(y)
        e = np.sqrt(np.maximum(uniform_filter1d(np.where(nan, 0, y ** 2), 20, axis=0), 0))
        e[nan] = np.nan
        out.append(e[::step])
    return np.stack(out, 1)                                                       # (m, nb, 4)


def precompute_multi(seg, win_s=10.0, hop_s=1.0):
    env = _env(seg)
    m = len(env)
    W, H = int(win_s * ENV_FS), int(hop_s * ENV_FS)
    lags = np.arange(W)
    lag1 = 60.0 / G * ENV_FS
    nfft = 4096
    f_bpm = np.fft.rfftfreq(nfft, 1 / ENV_FS) * 60
    reps = {k: [] for k in ("acf", "acf2", "acfh", "yin", "amdf", "cep", "lhs")}
    hann = np.hanning(W)
    for a in range(0, m - W + 1, H):
        w = env[a:a + W].reshape(W, -1)                                           # (W, C)
        valid = np.isnan(w).mean(axis=0) < 0.1
        med = np.nanmedian(w, axis=0, keepdims=True)
        w = np.where(np.isnan(w), med, w)
        w = np.minimum(w, 3 * med + 1e-12)
        d = w - uniform_filter1d(w, int(ENV_FS), axis=0, mode="reflect")
        C = d.shape[1]
        Fa = np.fft.rfft(d, 2 * W, axis=0)
        r = np.fft.irfft(Fa * np.conj(Fa), axis=0)[:W]                             # raw ACF (biased sum)
        ac = r / (W - lags)[:, None]
        ac = ac / (ac[0:1] + 1e-20)
        # YIN difference function via energies
        e2 = np.concatenate([np.zeros((1, C)), np.cumsum(d ** 2, axis=0)])
        tot = e2[-1]
        dif = np.empty_like(r)
        for tau in range(W):
            dif[tau] = (tot - e2[tau]) + (e2[W - tau] - 0) - 2 * r[tau]          # sum_{t<W-tau} x_t^2 + x_{t+tau}^2 - 2x_t x_{t+tau}
        dif[0] = 0
        cm = np.cumsum(dif[1:], axis=0) / np.arange(1, W)[:, None]
        cmndf = np.ones_like(dif)
        cmndf[1:] = dif[1:] / (cm + 1e-20)
        amdf = dif / (W - lags)[:, None]
        amdf = 1 - amdf / (amdf[1:].mean(axis=0, keepdims=True) + 1e-20)
        # cepstrum of windowed envelope
        S = np.abs(np.fft.rfft(d * hann[:, None], nfft, axis=0)) ** 2
        cep = np.fft.irfft(np.log(S + 1e-12 * S.max(axis=0, keepdims=True) + 1e-30), axis=0)[:W]
        # log harmonic sum on bpm grid
        logS = np.log(S + 1e-30)
        lhs = np.zeros((len(G), C))
        for k, wk in zip((1, 2, 3, 4), (1.0, 0.8, 0.6, 0.4)):
            lhs += wk * np.stack([np.interp(k * G, f_bpm, logS[:, j]) for j in range(C)], 1)

        def at(X, L):
            return np.stack([np.interp(L, lags, X[:, j], right=0.0) for j in range(C)], 1)   # (G, C)

        def z(X):
            return (X - X.mean(axis=0, keepdims=True)) / (X.std(axis=0, keepdims=True) + 1e-12)
        out = dict(acf=at(ac, lag1), acf2=at(ac, 2 * lag1), acfh=at(ac, lag1 / 2), yin=1 - at(cmndf, lag1),
                   amdf=at(amdf, lag1), cep=z(at(cep, lag1)), lhs=z(lhs))
        for k, v in out.items():
            v = v.T.reshape(len(BANDS_IDX), 4, len(G)).astype(np.float32)
            v[~valid.reshape(len(BANDS_IDX), 4)] = np.nan
            reps[k].append(v)
    return {k: np.array(v) for k, v in reps.items()}
