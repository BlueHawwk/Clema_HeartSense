"""Skoric et al. 2024 (IEEE JTEHM 12:348-358; the 'wavelets + matrix factorisation' paper of the literature review,
PMID 38606390), second stage: time-frequency masking and NMF with the lateral axis as the noise reference.
Source: Europe PMC full text, this part only via a summary -> details marked 'assumed'.
 1. AZ (dorso-ventral) and AX (lateral) of the same sensor, 200 Hz, band-pass 3-50 Hz.
 2. CWT of both (here: analytic Morlet, w0 = 6, 32 log-spaced frequencies 3-50 Hz - mother wavelet and scales not stated).
 3. binary TF mask = 1 where |C_AZ|^2 > |C_AX|^2 (AX energy is the noise estimate) -> masked AZ magnitude.
 4. NMF (rank 2) of |C_AX| first; NMF (rank 2) of the masked |C_AZ| initialised with H0 = H of AX; the SCG estimate is
    the first component W[:,0] H[0,:] (the paper uses MATLAB nnmf, ALS; here sklearn, coordinate descent, Frobenius).
    The paper then inverts the CWT with the AZ phase; for heart rate only the energy is needed, so the reconstructed
    magnitude squared summed over the scales is used as the SCG energy envelope (equivalent up to the CWT normalisation).
 5. HR (paper: ADA, not available) -> project read-outs: envelope ACF score (tail) / envelope spectrum (native).
 Every 2 s on 10 s windows, per chest sensor.
"""
from __future__ import annotations

import warnings

import numpy as np
from scipy.signal import butter, resample_poly, sosfilt
from sklearn.decomposition import NMF

from src.data.loader import fill_short_gaps
from src.full.common import Result, envelope_outputs

SOURCE = "Skoric et al. IEEE JTEHM 2024 (summary of the TF-mask + NMF stage)"
SR, STEP = 200, 2
FREQS = np.geomspace(3, 50, 32)
SOS = butter(3, (3, 50), btype="bandpass", fs=SR, output="sos")


def cwt(x):
    n = len(x); nf = 1 << int(np.ceil(np.log2(2 * n)))
    X = np.fft.fft(x, nf)
    f = np.fft.fftfreq(nf, 1 / SR)
    out = np.empty((len(FREQS), n), complex)
    for k, fc in enumerate(FREQS):
        s = 6 / (2 * np.pi * fc)                                   # Morlet scale for centre fc (w0 = 6)
        Psi = np.exp(-0.5 * (s * 2 * np.pi * f - 6) ** 2) * (f > 0)
        out[k] = np.fft.ifft(X * Psi)[:n]
    return out


def separate(az, ax):
    Cz, Cx = np.abs(cwt(az)), np.abs(cwt(ax))
    Mz = Cz * (Cz ** 2 > Cx ** 2)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        mx = NMF(2, init="nndsvda", max_iter=300, random_state=0)
        mx.fit_transform(Cx + 1e-9)
        Hx = mx.components_
        mz = NMF(2, init="custom", max_iter=300, random_state=0)
        W0 = np.maximum((Mz + 1e-9) @ np.linalg.pinv(Hx), 1e-6)
        W = mz.fit_transform(Mz + 1e-9, W=W0, H=Hx.copy())
        Hz = mz.components_
    return ((W[:, :1] @ Hz[:1]) ** 2).sum(0)                          # SCG energy over time (SR)


def run(ctx):
    acc = fill_short_gaps(ctx.seg.acc[:, :3, :], 25)
    nw = ctx.nw
    Wn = np.zeros((nw, 3, 500)); val = np.zeros((nw, 3), bool)
    for ch in range(3):
        if np.isnan(acc[:, ch, 2]).mean() > 0.9:
            continue
        nan = np.isnan(acc[:, ch, :]).any(1)
        z = sosfilt(SOS, resample_poly(np.nan_to_num(acc[:, ch, 2] - np.nanmean(acc[:, ch, 2])), 2, 5))
        x = sosfilt(SOS, resample_poly(np.nan_to_num(acc[:, ch, 0] - np.nanmean(acc[:, ch, 0])), 2, 5))
        for i in range(0, nw, STEP):
            b = ctx.end_env[i] * 4; a = b - 10 * SR
            if a < 0 or b > len(z) or nan[a * 5 // 2:b * 5 // 2].mean() > 0.1:
                continue
            e = separate(z[a:b], x[a:b])
            Wn[i, ch] = e.reshape(500, 4).mean(1); val[i, ch] = True
    for i in range(nw):
        if i % STEP:
            Wn[i] = Wn[i - 1]; val[i] = val[i - 1]
    F, has, nat = envelope_outputs(Wn, val)
    return Result(native=nat, evidence=F, has=has)


VARIANTS = {"F27_skoric_tfmask_nmf": run}
