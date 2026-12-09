"""Small helpers shared by the spectral-peak-tracking methods."""
from __future__ import annotations

import numpy as np


def local_peaks(s, lo=0, hi=None, min_rel=0.0):
    """Indices of local maxima of s within [lo, hi] (inclusive), sorted by height, with s >= min_rel * max(s[lo:hi])."""
    hi = len(s) - 1 if hi is None else min(hi, len(s) - 1)
    lo = max(lo, 0)
    if hi - lo < 2:
        return []
    seg = s[lo:hi + 1]
    i = np.flatnonzero((seg[1:-1] >= seg[:-2]) & (seg[1:-1] > seg[2:])) + 1
    if len(i) == 0:
        return []
    thr = min_rel * seg.max()
    i = [lo + k for k in i if seg[k] >= thr and seg[k] > 0]
    return sorted(i, key=lambda k: -s[k])


def poly_predict(values, deg, ahead=1):
    """Least-squares polynomial fit to the last values (x = 1..L) evaluated at x = L + ahead."""
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return np.nan
    if len(v) <= deg:
        return float(v[-1])
    x = np.arange(1, len(v) + 1)
    return float(np.polyval(np.polyfit(x, v, deg), len(v) + ahead))
