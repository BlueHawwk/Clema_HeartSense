"""WFPV (Temko, IEEE TBME 2017): Wiener filtering + phase vocoder, online tracking; offline variant with Viterbi decoding.
Implemented from the author's MATLAB code (github.com/andtem2000/PPG: PPG_WFPV_TBME2017.m,
PPG_WFPV_VD_TBME2017_offline.m, trans_prob.m, viterbi_path2.m, moving.m), including its quirks.

Mapping: the code averages two z-scored PPG channels -> here the z-scored 20-60 Hz z envelopes of the available chest
sensors (up to 3); accelerometer = x/y/z of the first chest sensor with data. Signals are 50 Hz (code: 125 Hz) ->
in-window causal 4th-order Butterworth 0.4-4 Hz, decimation to 25 Hz (code: same filter, decimation 125 -> 25).
Window 8 s, step 2 s, FFT 1024 on linspace(0, 25, 1024) (code quirk kept).
Only deviation: the spectrum is cropped to 40-200 BPM (code: 1-3 Hz = 60-180 BPM, the range of its data set); our
reference spans 71-167 BPM.
Wiener filters W1 (1 - acc/ppg, negatives -> -1) and W2 (ppg/(acc + ppg), history overwritten with the cleaned
spectrum), histories = current + 15 previous windows, each normalised by its std and summed.
Online: phase-vocoder refined frequencies, search range around the last peak (+-25 BPM, after 15 windows
max|successive change| + 5 BPM), 0.8/0.2 blend with a linear prediction when the jump > 5 BPM, delay correction
0.1 x sum of signs of the last 6 changes.
Offline (non-causal, uses the whole recording): Viterbi over the cropped bins with a transition matrix counted from the
reference HR of the OTHER recordings (leave-one-recording-out, as in the code), smoothed with moving(., 4), emissions =
the ensemble spectrum used directly as log-emissions (code quirk).
"""
from __future__ import annotations

import os
import pickle
import tempfile
from pathlib import Path

import numpy as np
from scipy.signal import butter, sosfilt

from src.bench import features as BF
from src.full.common import G, LAB, Result, hold, to_grid, zscore_map

SOURCE = "Temko A. Accurate heart rate monitoring during physical exercises using PPG. IEEE TBME 64(9), 2017"
FS, WIN_S, STEP, NFFT, HISTN = 25, 8, 2, 1024, 15
FR = np.linspace(0, 25, NFFT)
LOW, HIGH = int(np.argmin(np.abs(FR - 40 / 60))), int(np.argmin(np.abs(FR - 200 / 60)))
NB = HIGH - LOW + 1
BIN_BPM = 60 * (FR[1] - FR[0])
SOS = butter(4, (0.4, 4.0), btype="bandpass", fs=50, output="sos")


def moving(x, m):
    """MATLAB moving.m of the repository (causal mean + index remap) for a vector."""
    x = np.asarray(x, float)
    n = len(x)
    y = np.convolve(x, np.ones(m) / m)[:n]
    m2 = m // 2; odd = m % 2
    idx = [m - 1] * (m2 - 1 + odd) + list(range(m - 1, n)) + [n - 1] * m2
    return y[np.array(idx[:n])]


def _filt(w):
    return sosfilt(SOS, w, axis=0)[::2]


def window_spectra(ctx):
    """Per 2 s step: (step window index, E ensemble spectrum (NB,), refined freqs (NB,)) or None when no data."""
    env = ctx.c["rms_b20"][:, :3].astype(float)
    out = []
    Xprev = None
    h1, h2 = [], []
    for i in range(0, ctx.nw, STEP):
        b = ctx.end_env[i]; a = b - WIN_S * 50
        if a < 0:
            out.append(None); Xprev = None; continue
        w = env[a:b]
        v = np.isnan(w).mean(0) < 0.1
        acc, aok = ctx.acc_ref_win(i, WIN_S)
        if not v.any():
            out.append(None); Xprev = None; continue
        f = _filt(np.nan_to_num(w[:, v]))
        ppg = np.mean((f - f.mean(0)) / (f.std(0, ddof=1) + 1e-12), axis=1)
        A = _filt(acc)
        X = np.fft.fft(ppg, NFFT)[LOW:HIGH + 1]
        Aabs = np.abs(np.fft.fft(A, NFFT, axis=0))[LOW:HIGH + 1]
        if Xprev is None:
            fr = FR[LOW:HIGH + 1].copy()
        else:
            dphi = np.angle(X) - np.angle(Xprev)
            cand = (dphi[:, None] + 2 * np.pi * np.arange(20)[None, :]) / (2 * np.pi * 2)
            fr = cand[np.arange(NB), np.argmin(np.abs(cand - FR[LOW:HIGH + 1, None]), axis=1)]
            fr = moving(fr, 3)
        Xprev = X
        P = np.abs(X)
        accn = (Aabs / (Aabs.max(0, keepdims=True) + 1e-12)).sum(1) / 3
        h1.append(P / P.max()); S1 = np.mean(h1[-(HISTN + 1):], 0); S1n = S1 / S1.max()
        WF1 = 1 - accn / S1n; WF1[WF1 < 0] = -1
        C1 = P * WF1
        h2.append(P / P.max()); S2 = np.mean(h2[-(HISTN + 1):], 0); S2n = S2 / S2.max()
        WF2 = S2n / (accn + S2n)
        C2 = P * WF2
        h2[-1] = C2 / C2.max()
        E = C1 / C1.std(ddof=1) + C2 / C2.std(ddof=1)
        out.append((i, E, fr))
    return out


def online(steps):
    est, R, hist_int = [], None, 25.0
    res = {}
    for k, s in enumerate(steps):
        if s is None:
            continue
        i, E, fr = s
        if len(est) > 15:
            hist_int = np.max(np.abs(np.diff(est))) + 5
        w = int(round(hist_int / BIN_BPM))
        if R is None or len(R) == 0:
            ks = int(np.argmax(E))
        else:
            ks = R[int(np.argmax(E[R]))]
        raw = 60 * fr[ks]
        R = np.arange(max(ks - w, 0), min(ks + w, NB - 1) + 1)
        if len(est) > 5 and abs(raw - est[-1]) > 5:
            last = est[-5:]
            p = np.polyval(np.polyfit(np.arange(1, len(last) + 1), last, 1), len(last) + 1)
            cur = 0.8 * raw + 0.2 * p
        else:
            cur = raw
        est.append(cur)
        j0 = max(1, len(est) - 7)
        est[-1] = cur + 0.1 * np.sum(np.sign(np.diff(est[j0 - 1:])))
        res[i] = est[-1]
    return res


# ---------------- offline Viterbi
def _counts():
    p = LAB / "data/processed/full/wfpv_transition_counts.pkl"
    if p.exists():
        return pickle.load(open(p, "rb"))
    edges = np.linspace(40, 200, NB + 1)
    cnt = {}
    for f in sorted(BF.CACHE.glob("*.pkl")):
        c = pickle.load(open(f, "rb"))
        hr = c["polar"][::100].astype(float)                 # one value per 2 s
        b = np.clip(np.digitize(hr, edges) - 1, 0, NB - 1)
        T = cnt.setdefault(c["rec_id"], np.zeros((NB, NB)))
        ok = np.isfinite(hr)
        for t in range(len(hr) - 1):
            if ok[t] and ok[t + 1]:
                T[b[t], b[t + 1]] += 1
    p.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=p.parent); os.close(fd)
    pickle.dump(cnt, open(tmp, "wb")); os.replace(tmp, p)
    return cnt


def log_transitions(rec_id):
    cnt = _counts()
    T = sum(v for r, v in cnt.items() if r != rec_id)
    with np.errstate(invalid="ignore", divide="ignore"):
        T = T / T.sum(1, keepdims=True)
    T[~np.isfinite(T)] = np.finfo(float).eps
    T = np.array([moving(row, 4) for row in T])
    with np.errstate(divide="ignore"):
        return np.log(T)


def viterbi(logE, logTR):
    S, L = logE.shape
    v_old = np.diag(logTR) * logE[:, 0]                       # code quirk (product)
    ptr = np.zeros((S, L), int)
    for t in range(L):
        sc = v_old[:, None] + logTR                            # (from k, to s)
        ptr[:, t] = np.argmax(sc, axis=0)
        v_old = logE[:, t] + sc.max(axis=0)
    path = np.zeros(L, int); path[-1] = int(np.argmax(v_old))
    for t in range(L - 2, -1, -1):
        path[t] = ptr[path[t + 1], t + 1]
    return path


def _finish(ctx, steps, vals):
    nat = np.full(ctx.nw, np.nan); ev = np.zeros((ctx.nw, len(G))); has = np.zeros(ctx.nw, bool)
    for s in steps:
        if s is None:
            continue
        i, E, fr = s
        nat[i] = vals.get(i, np.nan)
        ev[i] = zscore_map(to_grid(60 * FR[LOW:HIGH + 1], E)); has[i] = True
    for i in range(ctx.nw):
        if i % STEP:
            ev[i] = ev[i - 1]; has[i] = has[i - 1]
    return nat, ev, has


def run_online(ctx):
    steps = window_spectra(ctx)
    nat, ev, has = _finish(ctx, steps, online(steps))
    return Result(native=hold(nat, STEP), evidence=ev, has=has)


def run_offline(ctx):
    steps = [s for s in window_spectra(ctx) if s is not None]
    if not steps:
        return Result(native=np.full(ctx.nw, np.nan), evidence=None, has=np.zeros(ctx.nw, bool))
    E = np.stack([s[1] for s in steps], 1)
    path = viterbi(E, log_transitions(ctx.c["rec_id"]))
    vals = {s[0]: 60 * s[2][path[k]] for k, s in enumerate(steps)}
    nat, _, has = _finish(ctx, steps, vals)
    return Result(native=hold(nat, STEP), evidence=None, has=has)


VARIANTS = {"F07_wfpv_online": run_online, "F07b_wfpv_offline_viterbi": run_offline}
