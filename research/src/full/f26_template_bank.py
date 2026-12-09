"""Cross-person template bank for ECG-free SCG beat detection (arXiv:2408.09513, 'ECG-free assessment of cardiac
valve events using SCG': templates from OTHER subjects; Centracchio et al. 2023 NCC detector).
Templates: the per-recording chest templates of this project (data/processed/windows/e18_templates.pkl, 0.35 s of
20-60 Hz z band per chest sensor, R01-R10) excluding every recording of the same session/person -> strictly
cross-person. For each chest channel the NCC with every bank template is computed and the maximum over the bank is
taken (best-matching template per position); beats = NCC peaks > 0.3, >= 0.33 s apart; IBI -> HR as in F21.
"""
from __future__ import annotations

import pickle

import numpy as np
from scipy.signal import find_peaks

from src.full.common import FS, G, LAB, Result, zscore_map

SOURCE = "arXiv:2408.09513 (cross-subject templates); Centracchio et al. Sensors 2023 (NCC)"
SESS = {"R01": "S01", "R02": "S02", "R03": "S03", "R04": "S04", "R05": "S05", "R06": "S06", "R07": "S07", "R08": "S07",
        "R09": "S07", "R10": "S08"}
TPL = pickle.load(open(LAB / "data/processed/windows/e18_templates.pkl", "rb"))
REF = int(0.33 * FS)


def ncc(x, T):
    L = len(T)
    T = (T - T.mean()) / (T.std() * L + 1e-12)
    num = np.convolve(x, T[::-1], "valid")
    cs = np.cumsum(np.r_[0, x]); cs2 = np.cumsum(np.r_[0, x ** 2])
    s = cs[L:] - cs[:-L]; s2 = cs2[L:] - cs2[:-L]
    return num / np.sqrt(np.maximum(s2 / L - (s / L) ** 2, 1e-12))


def run(ctx):
    me = ctx.seg.session
    bank = [v[:, ch] for r, v in TPL.items() if v is not None and SESS[r] != me for ch in range(3)]
    X = ctx.z_band(20, 60)
    beats = []
    for ch in range(3):
        x = X[:, ch]
        if np.isfinite(x).mean() < 0.1:
            beats.append(np.array([], int)); continue
        x = np.nan_to_num(x)
        r = np.max([ncc(x, T) for T in bank], 0)
        b, _ = find_peaks(r, height=0.3, distance=REF)
        beats.append(b)
    nat = np.full(ctx.nw, np.nan); ev = np.zeros((ctx.nw, len(G))); has = np.zeros(ctx.nw, bool)
    for i in range(ctx.nw):
        b = ctx.end_raw[i]; a = b - 10 * FS
        best = None
        for t in beats:
            ibi = np.diff(t[(t >= a) & (t < b)]) / FS
            ibi = ibi[(ibi >= 0.3) & (ibi <= 1.5)]
            if len(ibi) < 4:
                continue
            q = np.subtract(*np.percentile(ibi, [75, 25]))
            if best is None or q < best[0]:
                best = (q, ibi)
        if best is None:
            continue
        hr = 60 / best[1]
        nat[i] = np.median(hr); has[i] = True
        ev[i] = zscore_map(np.exp(-0.5 * ((G[None] - hr[:, None]) / 3) ** 2).sum(0))
    return Result(native=nat, evidence=ev, has=has)


VARIANTS = {"F26_template_bank_xperson": run}
