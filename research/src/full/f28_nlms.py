"""Multi-reference NLMS adaptive noise cancellation (Widrow B et al. Adaptive noise cancelling: principles and
applications. Proc IEEE 63(12), 1975; normalised LMS: Haykin, Adaptive Filter Theory). Catalogue #33.
Primary = chest z band-passed 1-30 Hz (100 Hz); references = x and y of the same sensor and the back sensor z, same
band; 16 taps per reference, step mu = 0.01, regularisation eps = 1e-6:
  w <- w + mu e(n) u(n) / (eps + ||u(n)||^2),  e = d - w^T u  (the cleaned SCG).
Envelope of e -> ACF score (tail) / envelope spectrum (native).
"""
from __future__ import annotations

import numpy as np
from scipy.signal import butter, sosfilt

from src.data.loader import fill_short_gaps
from src.full.common import FS, Result
from src.full.f19_rls import _env_out
from src.full.common import envelope_outputs

SOURCE = "Widrow et al. Proc IEEE 1975 (ANC); NLMS"
SOS = butter(4, (1, 30), btype="bandpass", fs=FS, output="sos")
ORDER, MU, EPS = 16, 0.01, 1e-6


def nlms(d, U):
    n, R = U.shape
    w = np.zeros(ORDER * R); buf = np.zeros((ORDER, R)); e = np.zeros(n)
    for k in range(n):
        buf[1:] = buf[:-1]; buf[0] = U[k]
        u = buf.ravel()
        e[k] = d[k] - w @ u
        w += MU * e[k] * u / (EPS + u @ u)
    return e


def run(ctx):
    acc = fill_short_gaps(ctx.seg.acc, 25)
    nan = np.isnan(acc).any(2)
    X = np.nan_to_num(acc - np.nanmedian(acc, 0))
    Y = sosfilt(SOS, X.reshape(len(X), -1), axis=0).reshape(X.shape)[::5]
    nan = nan[::5]
    out = np.full((len(Y), 3), np.nan)
    for ch in range(3):
        if nan[:, ch].mean() > 0.9:
            continue
        refs = [Y[:, ch, 0], Y[:, ch, 1]] + ([Y[:, 3, 2]] if nan[:, 3].mean() < 0.5 else [])
        U = np.column_stack(refs) / (np.std(refs) + 1e-12)
        e = nlms(Y[:, ch, 2] / (Y[:, ch, 2].std() + 1e-12), U)
        e[nan[:, ch]] = np.nan
        out[:, ch] = e
    E = np.repeat(out, 5, axis=0)[: len(ctx.seg.t)]
    Wn, val = _env_out(ctx, E)
    F, has, nat = envelope_outputs(Wn, val)
    return Result(native=nat, evidence=F, has=has)


VARIANTS = {"F28_nlms_multiref": run}
