"""H19: cross-sensor common-mode cancellation. For each target channel (z axis of a sensor), the band-passed signal is
predicted by least squares from the band-passed signals of the OTHER sensors (all axes, taps -L..L) over a block,
and the residual is kept. Gait shocks are coherent across sensors; SCG high-frequency vibrations are much less so
(coherence chest1-chest2 at rest 0.2 vs 0.4-0.8 in motion), so the residual favours the cardiac part.
Blocks are causal-compatible (fit on the block, apply on the block; on device: fit on previous block).
"""
from __future__ import annotations

import numpy as np

from src.methods import spectral_tracker as ST


def lag_embed(R, taps):
    n, c = R.shape
    cols = []
    for k in range(-taps, taps + 1):
        cols.append(np.roll(R, k, axis=0))
    X = np.concatenate(cols, axis=1)
    X[:taps] = 0; X[-taps:] = 0
    return X


def cancel_band(y_band, block=5000, taps=4, ridge=1e-3, targets=None, causal_fit=False):
    """y_band (n, 4, 3) band-passed, NaN allowed. Returns residual for z axes (n, 4) (NaN where target missing)."""
    n = len(y_band)
    out = np.full((n, 4), np.nan)
    targets = range(4) if targets is None else targets
    prev_w = {}
    for a in range(0, n, block):
        b = min(n, a + block)
        Y = y_band[a:b]
        avail = ~np.isnan(Y).any(axis=(0, 2))
        for t in targets:
            if not avail[t]:
                continue
            refs = [s for s in range(4) if s != t and avail[s]]
            if not refs:
                out[a:b, t] = Y[:, t, 2]
                continue
            R = Y[:, refs, :].reshape(b - a, -1)
            X = lag_embed(R, taps)
            yt = Y[:, t, 2]
            A = X.T @ X
            w = np.linalg.solve(A + ridge * np.trace(A) / len(A) * np.eye(len(A)), X.T @ yt)
            key = (t, tuple(refs))
            if causal_fit:
                w_use = prev_w.get(key, np.zeros_like(w))
                prev_w[key] = w
            else:
                w_use = w
            out[a:b, t] = yt - X @ w_use
    return out


def precompute_cc(seg, win_s=10.0, hop_s=1.0, bands=(2, 3), taps=4, block_s=10.0, causal_fit=False):
    from scipy.ndimage import uniform_filter1d
    step = int(ST.FS / ST.ENV_FS)
    env = []
    for bi in bands:
        y = ST._causal_band(seg.acc, *ST.BANDS[bi])
        r = cancel_band(y, int(block_s * ST.FS), taps, causal_fit=causal_fit)      # (n,4)
        nan = np.isnan(r)
        e = np.sqrt(np.maximum(uniform_filter1d(np.where(nan, 0, r ** 2), 20, axis=0), 0))
        e[nan] = np.nan
        env.append(e[::step])
    env = np.stack(env, 1)                                   # (m, nb, 4)
    m = len(env)
    W, H = int(win_s * ST.ENV_FS), int(hop_s * ST.ENV_FS)
    lags = np.arange(W)
    lag1 = 60.0 / ST.GRID * ST.ENV_FS
    A1, A2, AH = [], [], []
    for a in range(0, m - W + 1, H):
        w = env[a:a + W]
        valid = np.isnan(w).mean(axis=0) < 0.1
        med = np.nanmedian(w, axis=0, keepdims=True)
        w = np.where(np.isnan(w), med, w)
        w = np.minimum(w, 3 * med + 1e-12)
        d = w - uniform_filter1d(w, int(ST.ENV_FS), axis=0, mode="reflect")
        Fa = np.fft.rfft(d, 2 * W, axis=0)
        ac = np.fft.irfft(Fa * np.conj(Fa), axis=0)[:W] / (W - lags)[:, None, None]
        ac = ac / (ac[0:1] + 1e-20)
        acr = ac.reshape(W, -1)

        def at(L):
            return np.stack([np.interp(L, lags, acr[:, j], right=0.0) for j in range(acr.shape[1])], 0).reshape(
                len(bands), 4, len(ST.GRID))
        r = [at(lag1), at(2 * lag1), at(lag1 / 2)]
        for arr in r:
            arr[~valid] = np.nan
        A1.append(r[0].astype(np.float32)); A2.append(r[1].astype(np.float32)); AH.append(r[2].astype(np.float32))
    return dict(A1x=np.array(A1), A2x=np.array(A2), AHx=np.array(AH), x_bands=list(bands))
