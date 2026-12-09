"""PROJECT ADAPTATION (not a published recipe). Spectrogram NMF separation of gait and heart components (the 2024 'wavelets + matrix factorisation' SCG gait
separation, PubMed 38606390 - authors to verify; NMF: Lee DD, Seung HS, Nature 1999; supervised-by-cadence component
assignment as in NMF-based source separation of periodic interferers).
 1. magnitude spectrogram of the raw chest z axis (500 Hz): Hann 128, hop 10 (50 Hz frames), 4-100 Hz bins, per 10 s
    window (500 frames).
 2. NMF (sklearn, KL divergence, multiplicative updates, K = 6 components, nndsvda init, 200 iterations).
 3. each component's activation (500 samples at 50 Hz) is analysed: components whose activation spectrum peak lies
    within 10 % of a cadence harmonic (0.5x, 1x, 2x) while moving are 'gait'; the remaining ones are 'heart'.
 4. the summed activation of the heart components is the cleaned cardiac envelope -> ACF score / envelope spectrum.
    At rest all components are kept (equivalent to the band energy envelope).
"""
from __future__ import annotations

import warnings

import numpy as np
from sklearn.decomposition import NMF

from src.full.common import ENV_FS, FS, G, Result, envelope_outputs, hold

SOURCE = "Lee & Seung 1999 (NMF); PubMed 38606390 (SCG gait separation)"
NWIN, HOP, K, STEP = 128, 10, 6, 2
FR = np.fft.rfftfreq(NWIN, 1 / FS)
BAND = (FR >= 4) & (FR <= 100)


def run(ctx):
    nw = ctx.nw
    Wn = np.zeros((nw, 3, 500)); val = np.zeros((nw, 3), bool)
    fA = np.fft.rfftfreq(2048, 1 / ENV_FS) * 60
    for ch in range(3):
        x = ctx.z_raw[:, ch]
        if np.isnan(x).mean() > 0.9:
            continue
        nan = np.isnan(x)
        xx = np.nan_to_num(x - np.nanmean(x))
        n = (len(xx) - NWIN) // HOP + 1
        S = np.abs(np.fft.rfft(np.lib.stride_tricks.sliding_window_view(xx, NWIN)[::HOP][:n] * np.hanning(NWIN), axis=1))[:, BAND]
        for i in range(0, nw, STEP):
            b = ctx.end_env[i]; a = b - 500
            if a < 0 or b > len(S) or nan[a * HOP:b * HOP].mean() > 0.1:
                continue
            V = S[a:b].T + 1e-9
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                m = NMF(K, init="nndsvda", beta_loss="kullback-leibler", solver="mu", max_iter=200, random_state=0)
                W = m.fit_transform(V); Hm = m.components_
            keep = np.ones(K, bool)
            if ctx.moving[i]:
                cad = ctx.cad[i]
                for k in range(K):
                    h = Hm[k] - Hm[k].mean()
                    P = np.abs(np.fft.rfft(h * np.hanning(500), 2048))
                    sel = (fA >= 20) & (fA <= 400)
                    f = fA[sel][np.argmax(P[sel])]
                    keep[k] = not any(abs(f - r * cad) <= 0.1 * r * cad for r in (0.5, 1, 2))
            if not keep.any():
                continue
            env = (Hm[keep] * W[:, keep].sum(0)[:, None]).sum(0)      # heart part of the spectrogram, summed over f
            Wn[i, ch] = env; val[i, ch] = True
    for i in range(nw):
        if i % STEP:
            Wn[i] = Wn[i - 1]; val[i] = val[i - 1]
    F, has, nat = envelope_outputs(Wn, val)
    return Result(native=nat, evidence=F, has=has)


VARIANTS = {"F27b_nmf_cadence_assignment": run}
