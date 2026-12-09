"""H17: gait-phase (cyclostationary) normalisation of the SCG envelope.

Idea (machinery diagnostics: cyclostationary / order-domain normalisation; here applied to gait):
the step impacts are locked to the gait phase phi. Within a history H (default 30 s), for every phase bin b
estimate mean mu_b and robust spread sd_b of the envelope; x(t) = (e(t) - mu_b(phi(t))) / sd_b(phi(t)).
Everything phase-locked to gait (mean pattern AND its variance) is equalised; the heartbeat, not locked to gait,
keeps its own periodicity. Then the usual envelope ACF is computed on x.

Gait phase: step events (causal peak picking, step_template.step_events) -> stride phase in [0,1) by linear
interpolation between events, stride = 2 steps (parity by event index). Needs the next event -> latency <= 1 step.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import uniform_filter1d

from src.methods import spectral_tracker as ST
from src.methods.step_template import step_events

ENV_FS = ST.ENV_FS


def stride_phase(acc, n_env, step=10):
    pk, _ = step_events(acc)
    pk = (pk // step).astype(int)
    phase = np.full(n_env, np.nan)
    for i in range(len(pk) - 1):
        a, b = pk[i], pk[i + 1]
        if b <= a or (b - a) > 1.5 * ENV_FS:          # gap or no walking -> undefined
            continue
        frac = np.arange(b - a) / (b - a)
        phase[a:b] = ((i % 2) + frac) / 2.0
    return phase, pk


def normalise(env, phase, nbins=24, hist_s=30.0, min_count=6):
    """env (m, C) envelope; phase (m,). Causal: statistics from the past hist_s seconds, updated every 1 s."""
    m, C = env.shape
    out = np.full_like(env, np.nan)
    H, U = int(hist_s * ENV_FS), int(ENV_FS)
    b = np.where(np.isnan(phase), -1, np.minimum((phase * nbins).astype(int), nbins - 1))
    for start in range(0, m, U):
        stop = min(m, start + U)
        lo = max(0, stop - H)
        bb, ee = b[lo:stop], env[lo:stop]
        mu = np.full((nbins, C), np.nan)
        sd = np.full((nbins, C), np.nan)
        for k in range(nbins):
            sel = bb == k
            if sel.sum() >= min_count:
                v = ee[sel]
                mu[k] = np.nanmedian(v, axis=0)
                sd[k] = 1.4826 * np.nanmedian(np.abs(v - mu[k]), axis=0) + 1e-9
        cur_b = b[start:stop]
        ok = (cur_b >= 0)
        seg = env[start:stop].copy()
        if ok.any():
            kk = cur_b[ok]
            good = ~np.isnan(mu[kk]).any(axis=1)
            idx = np.flatnonzero(ok)[good]
            kk = kk[good]
            gmed = np.nanmedian(np.where(np.isnan(sd), np.nan, sd), axis=0)
            seg[idx] = (seg[idx] - mu[kk]) / sd[kk] * gmed   # back to the envelope scale
        # samples without gait phase (rest) keep the raw envelope
        out[start:stop] = seg
    return out


def precompute_cyclo(seg, win_s=10.0, hop_s=1.0, bands=(1, 2, 3), nbins=24, hist_s=30.0):
    acc = seg.acc
    step = int(ST.FS / ENV_FS)
    env = []
    for bi in bands:
        lo, hi = ST.BANDS[bi]
        y = ST._causal_band(acc, lo, hi)
        sq = np.concatenate([y ** 2, np.nansum(y ** 2, axis=2, keepdims=True) *
                             np.where(np.isnan(y).any(axis=2, keepdims=True), np.nan, 1)], axis=2)
        nan = np.isnan(sq)
        e = np.sqrt(np.maximum(uniform_filter1d(np.where(nan, 0, sq), 20, axis=0), 0))
        e[nan] = np.nan
        env.append(e[::step].reshape(-1, 16))
    env = np.stack(env, 1)                                   # (m, nb, 16)
    m = len(env)
    phase, _ = stride_phase(acc, m, step)
    flat = env.reshape(m, -1)
    norm = normalise(flat, phase, nbins, hist_s).reshape(env.shape)
    W, Hh = int(win_s * ENV_FS), int(hop_s * ENV_FS)
    lags = np.arange(W)
    lag1 = 60.0 / ST.GRID * ENV_FS
    A1, A2, AH, PH = [], [], [], []
    for a in range(0, m - W + 1, Hh):
        w = norm[a:a + W]
        valid = np.isnan(w).mean(axis=0) < 0.1
        med = np.nanmedian(w, axis=0, keepdims=True)
        w = np.where(np.isnan(w), med, w)
        w = np.minimum(w, med + 3 * np.abs(med) + 1e-12)
        d = w - uniform_filter1d(w, int(ENV_FS), axis=0, mode="reflect")
        Fa = np.fft.rfft(d, 2 * W, axis=0)
        ac = np.fft.irfft(Fa * np.conj(Fa), axis=0)[:W] / (W - lags)[:, None, None]
        ac = ac / (ac[0:1] + 1e-20)
        acr = ac.reshape(W, -1)

        def at(L):
            return np.stack([np.interp(L, lags, acr[:, j], right=0.0) for j in range(acr.shape[1])], 0).reshape(
                w.shape[1], 16, len(ST.GRID))
        r = [at(lag1), at(2 * lag1), at(lag1 / 2)]
        for arr in r:
            arr[~valid] = np.nan
        A1.append(r[0].astype(np.float32)); A2.append(r[1].astype(np.float32)); AH.append(r[2].astype(np.float32))
        PH.append(float(np.mean(~np.isnan(phase[a:a + W]))))
    return dict(A1c=np.array(A1), A2c=np.array(A2), AHc=np.array(AH), phase_frac=np.array(PH), cyc_bands=list(bands))


# ---------------- H18: masked ("slotted") ACF over quiet gait phases ----------------

def quiet_mask(env_sum, phase, nbins=24, hist_s=30.0, ratio=1.6, dilate=1, min_count=6):
    """1 = quiet gait phase (or no gait = rest), 0 = loud (impact) phase. Causal statistics (past hist_s)."""
    m = len(env_sum)
    mask = np.ones(m)
    H, U = int(hist_s * ENV_FS), int(ENV_FS)
    b = np.where(np.isnan(phase), -1, np.minimum((phase * nbins).astype(int), nbins - 1))
    for start in range(0, m, U):
        stop = min(m, start + U)
        lo = max(0, stop - H)
        bb, ee = b[lo:stop], env_sum[lo:stop]
        med = np.full(nbins, np.nan)
        for k in range(nbins):
            sel = (bb == k) & ~np.isnan(ee)
            if sel.sum() >= min_count:
                med[k] = np.median(ee[sel])
        if np.isnan(med).all():
            continue
        loud = med > ratio * np.nanmin(med)
        loud = np.where(np.isnan(med), True, loud)
        if dilate:
            loud = loud | np.roll(loud, 1) | np.roll(loud, -1)
        cb = b[start:stop]
        mk = np.ones(stop - start)
        sel = cb >= 0
        mk[sel] = (~loud[cb[sel]]).astype(float)
        mask[start:stop] = mk
    return mask


def masked_acf(x, mask, W):
    """x (W, C), mask (W,) -> (W, C) normalised slotted ACF. Pairs with mask product 0 are ignored."""
    xm = x * mask[:, None]
    Fx = np.fft.rfft(xm, 2 * W, axis=0)
    num = np.fft.irfft(Fx * np.conj(Fx), axis=0)[:W]
    Fm = np.fft.rfft(mask, 2 * W)
    den = np.fft.irfft(Fm * np.conj(Fm))[:W]
    ac = num / np.maximum(den, 1.0)[:, None]
    ac[den < 0.15 * W] = 0.0                 # too few pairs at this lag
    return ac / (ac[0:1] + 1e-20)


def precompute_masked(seg, win_s=10.0, hop_s=1.0, bands=(1, 2, 3), ratio=1.6, nbins=24, hist_s=30.0):
    acc = seg.acc
    step = int(ST.FS / ENV_FS)
    env = []
    for bi in bands:
        lo, hi = ST.BANDS[bi]
        y = ST._causal_band(acc, lo, hi)
        sq = np.concatenate([y ** 2, np.nansum(y ** 2, axis=2, keepdims=True) *
                             np.where(np.isnan(y).any(axis=2, keepdims=True), np.nan, 1)], axis=2)
        nan = np.isnan(sq)
        e = np.sqrt(np.maximum(uniform_filter1d(np.where(nan, 0, sq), 20, axis=0), 0))
        e[nan] = np.nan
        env.append(e[::step].reshape(-1, 16))
    env = np.stack(env, 1)
    m = len(env)
    phase, _ = stride_phase(acc, m, step)
    zch = [i for i, (s, a) in enumerate(ST.CHANNELS) if a == "z"]
    esum = np.nanmean(env[:, :, zch], axis=(1, 2))
    mask_all = quiet_mask(esum, phase, nbins, hist_s, ratio)
    W, Hh = int(win_s * ENV_FS), int(hop_s * ENV_FS)
    lags = np.arange(W)
    lag1 = 60.0 / ST.GRID * ENV_FS
    A1, A2, AH, QF = [], [], [], []
    for a in range(0, m - W + 1, Hh):
        w = env[a:a + W]
        mk = mask_all[a:a + W]
        valid = np.isnan(w).mean(axis=0) < 0.1
        w = np.where(np.isnan(w), np.nanmedian(w, axis=0, keepdims=True), w)
        q = mk > 0
        med = np.median(w[q], axis=0, keepdims=True) if q.sum() > 20 else np.median(w, axis=0, keepdims=True)
        w = np.minimum(w, 3 * med + 1e-12)
        # detrend with the mean of quiet samples (loud ones are excluded anyway)
        mu = (w * mk[:, None, None]).sum(0, keepdims=True) / max(mk.sum(), 1)
        d = (w - mu).reshape(W, -1)
        ac = masked_acf(d, mk, W)

        def at(L):
            return np.stack([np.interp(L, lags, ac[:, j], right=0.0) for j in range(ac.shape[1])], 0).reshape(
                w.shape[1], 16, len(ST.GRID))
        r = [at(lag1), at(2 * lag1), at(lag1 / 2)]
        for arr in r:
            arr[~valid] = np.nan
        A1.append(r[0].astype(np.float32)); A2.append(r[1].astype(np.float32)); AH.append(r[2].astype(np.float32))
        QF.append(float(mk.mean()))
    return dict(A1m=np.array(A1), A2m=np.array(A2), AHm=np.array(AH), quiet_frac=np.array(QF), m_bands=list(bands))
