"""Spectral-candidate HR estimator family ("SCT"): multi-band, multi-channel envelope spectra + motion-reference
spectral suppression + harmonic/sub-harmonic summation + HMM tracking with abstention.

Two stages so that many variants can be evaluated cheaply:
  precompute(seg)  -> per 1 s step: envelope spectra (band x channel x bpm-grid), motion reference spectrum, motion level
                      (CAUSAL: window ends at the output time; filters are causal sosfilt; only the 40 ms envelope
                      smoother is centred = 20 ms look-ahead)
  estimate(pre, P) -> hr, conf per step (P = parameter dict)
Inputs: accelerometers only (no labels, no Polar).
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import uniform_filter1d, gaussian_filter1d
from scipy.signal import butter, sosfilt

from src.data.loader import fill_short_gaps

FS = 500.0
ENV_FS = 50.0
GRID = np.arange(40.0, 201.0, 1.0)            # bpm grid of the tracker
BANDS = ((5, 15), (10, 30), (20, 60), (30, 80), (50, 120))
CHANNELS = [(s, a) for s in range(4) for a in ("x", "y", "z", "n")]   # sensor index x axis (n = norm)
NFFT = 4096


def _causal_band(acc, lo, hi):
    x = fill_short_gaps(acc.reshape(len(acc), -1), 25)
    nan = np.isnan(x)
    med = np.nanmedian(x, axis=0)
    x0 = np.where(nan, np.nan_to_num(med)[None, :], x) - np.nan_to_num(med)[None, :]
    sos = butter(4, (lo, hi), btype="bandpass", fs=FS, output="sos")
    y = sosfilt(sos, x0, axis=0)
    y[nan] = np.nan
    return y.reshape(acc.shape)


def precompute(seg, win_s=10.0, hop_s=1.0, bands=BANDS):
    acc = seg.acc
    n = len(acc)
    step = int(FS / ENV_FS)
    env = []
    for lo, hi in bands:
        y = _causal_band(acc, lo, hi)                                         # (n,4,3)
        sq = np.concatenate([y ** 2, np.nansum(y ** 2, axis=2, keepdims=True) *
                             np.where(np.isnan(y).any(axis=2, keepdims=True), np.nan, 1)], axis=2)
        nan = np.isnan(sq)
        e = np.sqrt(np.maximum(uniform_filter1d(np.where(nan, 0, sq), 20, axis=0), 0))
        e[nan] = np.nan
        env.append(e[::step].reshape(-1, 16))
    env = np.stack(env, 1)                                                    # (m, nb, 16)
    mag = np.linalg.norm(acc, axis=2)                                         # (n,4)
    low = _causal_band(mag[:, :, None], 0.7, 4.0)[:, :, 0][::step]           # (m,4)
    W, H = int(win_s * ENV_FS), int(hop_s * ENV_FS)
    f = np.fft.rfftfreq(NFFT, 1 / ENV_FS) * 60
    hann = np.hanning(W)
    T, S, VALID, M, MOT, MCH, A1, A2, AH = [], [], [], [], [], [], [], [], []
    lag1 = 60.0 / GRID * ENV_FS                                               # period in envelope samples
    lags = np.arange(W)
    for a in range(0, len(env) - W + 1, H):
        w = env[a:a + W]                                                      # (W, nb, 16)
        nanfrac = np.isnan(w).mean(axis=0)
        valid = nanfrac < 0.1
        med = np.nanmedian(w, axis=0, keepdims=True)
        w = np.where(np.isnan(w), med, w)
        w = np.minimum(w, 3 * med + 1e-12)                                     # robust cap (legacy idea)
        # periodicity representation (legacy-style): 1 s moving-average detrend, unbiased normalised ACF
        d = w - uniform_filter1d(w, int(ENV_FS), axis=0, mode="reflect")
        Fa = np.fft.rfft(d, 2 * W, axis=0)
        ac = np.fft.irfft(Fa * np.conj(Fa), axis=0)[:W] / (W - lags)[:, None, None]
        ac = ac / (ac[0:1] + 1e-20)
        acr = ac.reshape(W, -1)
        def at(L):
            return np.stack([np.interp(L, lags, acr[:, j], right=0.0) for j in range(acr.shape[1])], 0).reshape(
                w.shape[1], 16, len(GRID))
        a1, a2, ah = at(lag1), at(2 * lag1), at(lag1 / 2)
        for arr in (a1, a2, ah):
            arr[~valid] = np.nan
        A1.append(a1.astype(np.float32)); A2.append(a2.astype(np.float32)); AH.append(ah.astype(np.float32))
        w = w - w.mean(axis=0, keepdims=True)
        F = np.abs(np.fft.rfft(w * hann[:, None, None], NFFT, axis=0)) ** 2  # (k, nb, 16)
        P = np.stack([np.interp(GRID, f, F[:, b, c]) for b in range(F.shape[1]) for c in range(16)], 0)
        P = P.reshape(F.shape[1], 16, len(GRID))
        P = P / (P.sum(axis=2, keepdims=True) + 1e-30)
        P[~valid] = np.nan
        lw = low[a:a + W]
        lv = ~np.isnan(lw).any(axis=0)
        lw = np.nan_to_num(lw[:, lv]) if lv.any() else np.zeros((W, 1))
        lw = lw - lw.mean(axis=0)
        LF = (np.abs(np.fft.rfft(lw * hann[:, None], NFFT, axis=0)) ** 2).sum(axis=1)
        Mspec = np.interp(GRID, f, LF)
        # step harmonics above 200 bpm are folded in via 0.5x (stride) -> keep plain spectrum on grid
        M.append(Mspec / (Mspec.max() + 1e-30))
        MOT.append(float(np.sqrt(np.mean(lw ** 2))))
        MCH.append(np.sqrt(np.nanmean(lw ** 2, axis=0)).mean() if lw.size else 0.0)
        T.append(seg.t[0] + (a + W) / ENV_FS)
        S.append(P.astype(np.float32))
        VALID.append(valid)
    return dict(t=np.array(T), S=np.array(S), valid=np.array(VALID), M=np.array(M, dtype=np.float32),
                motion=np.array(MOT), seg_id=seg.seg_id, rec_id=seg.rec_id, session=seg.session,
                bands=list(bands), win_s=win_s, A1=np.array(A1), A2=np.array(A2), AH=np.array(AH))


DEFAULT = dict(
    bands=(1, 2),                 # indices into BANDS: 10-30, 20-60
    sensors=(0, 1, 2, 3),
    axes=("z", "n"),
    fusion="wmean",               # mean | wmean (peakiness-weighted) | geo
    h2=0.5, h_sub=0.5,            # harmonic summation: + h2*P(2f) ; - h_sub*P(f/2) penalty against sub-harmonics
    alpha=0.0, mot_ref=0.5,       # motion-reference suppression strength, motion rms at which it is full
    beta=1.0,                     # emission sharpness
    sig_rest=1.5, sig_move=3.0,   # tracker drift (bpm per step) at rest / in motion
    mix=0.01, prior=(90, 30),
    mode="forward", lag=0,        # forward | fixedlag | viterbi
    conf_min=0.0,                 # abstain below this posterior mass (within +-3 bpm)
    rep="spec",                   # spec (envelope spectrum) | acf (envelope autocorrelation, legacy-style score)
    w2=0.25, wh=0.0,              # acf score = (1-w2)*ac(T) + w2*max(ac(2T),0) - wh*max(ac(T/2),0)
    emission="pow",               # pow: (E/max)^beta | exp: exp(beta*(E-max))  (legacy uses exp with beta=2)
    chan_weight="none",           # acf fusion weights: none | peak (max score of the channel, clipped >0)
    cad_pen=0.0, cad_tol=0.06,    # cadence-harmonic penalty (k*cadence, k in cad_mult), gated by motion level
    cad_mult=(0.5, 1.0, 2.0), cad_mot=0.3,
)


def fuse_acf(pre, p):
    sel = list(p["bands"])
    ch = [i for i, (s_, a) in enumerate(CHANNELS) if s_ in p["sensors"] and a in p["axes"]]
    def take(X):
        X = X[:, sel][:, :, ch]
        return X.reshape(len(X), -1, len(GRID)).astype(np.float64)
    A1, A2, AH = take(pre["A1"]), take(pre["A2"]), take(pre["AH"])
    valid = ~np.isnan(A1).any(axis=2)
    S = (1 - p["w2"]) * A1 + p["w2"] * np.maximum(np.nan_to_num(A2), 0) - p["wh"] * np.maximum(np.nan_to_num(AH), 0)
    S = np.nan_to_num(S)
    if p["chan_weight"] == "peak":
        w = np.maximum(S.max(axis=2), 0) * valid
    else:
        w = valid.astype(float)
    F = (S * w[..., None]).sum(1) / np.maximum(w.sum(1, keepdims=True), 1e-12)
    return F, valid.any(axis=1)


def fuse(pre, p):
    if p.get("rep") == "acf":
        return fuse_acf(pre, p)
    S = pre["S"][:, list(p["bands"])]                                          # (nw, nb, 16, G)
    ch = [i for i, (s, a) in enumerate(CHANNELS) if s in p["sensors"] and a in p["axes"]]
    S = S[:, :, ch].reshape(len(S), -1, len(GRID)).astype(np.float64)       # (nw, C, G)
    valid = ~np.isnan(S).any(axis=2)
    S = np.nan_to_num(S)
    if p["fusion"] == "geo":
        L = np.log(S + 1e-6)
        F = np.exp((L * valid[..., None]).sum(1) / np.maximum(valid.sum(1, keepdims=True), 1))
    else:
        if p["fusion"] == "wmean":   # weight = peakiness: max / mean of spectrum (flat spectra get low weight)
            w = S.max(axis=2) / (S.mean(axis=2) + 1e-12) * valid
            w = np.maximum(w - 1.0, 0) ** 2
        else:
            w = valid.astype(float)
        F = (S * w[..., None]).sum(1) / np.maximum(w.sum(1, keepdims=True), 1e-12)
    F = F / (F.max(axis=1, keepdims=True) + 1e-30)
    return F, valid.any(axis=1)


def harmonic(F, p):
    G = GRID
    out = F.copy()
    if p["h2"]:
        out += p["h2"] * np.stack([np.interp(2 * G, G, r, right=0) for r in F])
    if p["h_sub"]:
        out -= p["h_sub"] * np.stack([np.interp(G / 2, G, r, left=0) for r in F])
    return np.maximum(out, 0)


def suppress_motion(F, pre, p):
    if not p["alpha"]:
        return F
    lvl = np.clip(pre["motion"] / p["mot_ref"], 0, 1)[:, None]
    return F * (1 - p["alpha"] * lvl * pre["M"])


def track(E, motion, p, has_data, extra_lik=None):
    G = len(GRID)
    nw = len(E)
    moving = (motion > 0.3).astype(float)
    sig = p["sig_rest"] + (p["sig_move"] - p["sig_rest"]) * moving
    prior = np.exp(-0.5 * ((GRID - p["prior"][0]) / p["prior"][1]) ** 2)
    prior /= prior.sum()
    if p.get("emission") == "exp":
        beta_t = np.where(motion > p.get("cad_mot", 0.3), p.get("beta_move", p["beta"]), p["beta"])[:, None]
        Lk = np.exp(beta_t * (E - E.max(axis=1, keepdims=True)))
    else:
        E = np.maximum(E, 0)
        Lk = (E / (E.max(axis=1, keepdims=True) + 1e-30)) ** p["beta"] + 1e-3
    Lk[~has_data] = 1.0
    if extra_lik is not None:
        Lk = Lk * extra_lik

    def predict(a, s):
        b = gaussian_filter1d(a, s, mode="constant")
        b = (1 - p["mix"]) * b / b.sum() + p["mix"] / G
        return b

    alpha = np.zeros((nw, G))
    a = prior
    for t in range(nw):
        a = predict(a, sig[t]) * Lk[t]
        a /= a.sum()
        alpha[t] = a
    if p["mode"] == "forward":
        post = alpha
    elif p["mode"] == "fixedlag":
        D = p["lag"]
        post = np.zeros_like(alpha)
        # backward messages computed over a sliding horizon of D steps
        for t in range(nw):
            beta = np.ones(G)
            for u in range(min(nw - 1, t + D), t, -1):
                beta = Lk[u] * beta
                beta = gaussian_filter1d(beta, sig[u], mode="constant")  # symmetric kernel: transpose == itself
                beta = (1 - p["mix"]) * beta + p["mix"] * beta.mean()
                beta /= beta.max()
            q = alpha[t] * beta
            post[t] = q / q.sum()
    elif p["mode"] == "viterbi":
        logL = np.log(Lk)
        dpm = np.log(prior) + logL[0]
        back = np.zeros((nw, G), dtype=np.int32)
        d = GRID[:, None] - GRID[None, :]
        for t in range(1, nw):
            logT = np.log((1 - p["mix"]) * np.exp(-0.5 * (d / sig[t]) ** 2) / (np.sqrt(2 * np.pi) * sig[t]) + p["mix"] / G)
            cand = dpm[None, :] + logT
            back[t] = np.argmax(cand, axis=1)
            dpm = cand[np.arange(G), back[t]] + logL[t]
        path = np.zeros(nw, dtype=int)
        path[-1] = int(np.argmax(dpm))
        for t in range(nw - 1, 0, -1):
            path[t - 1] = back[t, path[t]]
        post = alpha.copy()
        hr = GRID[path]
        conf = np.array([alpha[t][np.abs(GRID - hr[t]) <= 3].sum() for t in range(nw)])
        return hr, conf
    i = np.argmax(post, axis=1)
    hr = GRID[i]
    conf = np.array([post[t][np.abs(GRID - hr[t]) <= 3].sum() for t in range(nw)])
    return hr, conf


def estimate(pre, params=None, extra_lik=None):
    p = {**DEFAULT, **(params or {})}
    F, has = fuse(pre, p)
    if p.get("rep") == "acf":
        E = F
        if p["alpha"]:
            lvl = np.clip(pre["motion"] / p["mot_ref"], 0, 1)[:, None]
            E = F - p["alpha"] * lvl * pre["M"]
        if p["cad_pen"]:
            cad = GRID[np.argmax(pre["M"], axis=1)]                           # dominant motion rhythm (step or stride)
            gate = (pre["motion"] > p["cad_mot"])[:, None]
            pen = np.zeros_like(E)
            for k in p["cad_mult"]:
                pen = np.maximum(pen, (np.abs(GRID[None, :] - k * cad[:, None]) <= p["cad_tol"] * k * cad[:, None]))
            E = E - p["cad_pen"] * pen * gate
    else:
        F = suppress_motion(F, pre, p)
        E = harmonic(F, p)
    hr, conf = track(E, pre["motion"], p, has, extra_lik)
    out_hr = np.where(conf >= p["conf_min"], hr, np.nan)
    out_hr[~has] = np.nan
    # t = end of the analysis window the estimate refers to; extra latency = lag steps (fixedlag) or offline (viterbi)
    return pre["t"], out_hr, conf
