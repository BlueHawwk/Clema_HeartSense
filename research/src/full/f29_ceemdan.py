"""CEEMDAN (Torres ME, Colominas MA, Schlotthauer G, Flandrin P. A complete ensemble empirical mode decomposition with
adaptive noise. IEEE ICASSP 2011, pp. 4144-4147). Catalogue #12.
 IMF_1 = mean_i EMD_1(x + eps0 w_i); r_1 = x - IMF_1;
 IMF_k = mean_i EMD_1(r_{k-1} + eps_{k-1} EMD_{k-1}(w_i)); r_k = r_{k-1} - IMF_k   (k >= 2)
 I = 50 realisations of white noise, eps0 = 0.2 std(x), eps_k = eps0 std(r_k) (as in the paper's experiments).
EMD_j(.) = j-th IMF from the EMD of f12 (Cauchy SD < 0.2, max 10 sifts). Up to 6 IMFs.
Use as F12: cardiac IMF chosen by its mean frequency in 40-200 bpm, away from cadence harmonics while moving, ties ->
energy; every 2 s on the 10 s chest envelope.
"""
from __future__ import annotations

import numpy as np

from src.bench import core as C
from src.full.common import ENV_FS, G, Result, env_windows, hold
from src.full.f12_vmd_emd import _pick, emd

SOURCE = "Torres et al. ICASSP 2011"
I, EPS0, K, STEP = 50, 0.2, 6, 2


def ceemdan(x, rng):
    W = rng.standard_normal((I, len(x)))
    EW = [emd(w, nimf=K) for w in W]                       # noise IMFs, reused at every stage

    def ek(w_imfs, k):
        return w_imfs[k - 1] if len(w_imfs) >= k else np.zeros(len(x))

    imfs = []
    eps = EPS0 * x.std()
    first = np.mean([emd(x + eps * ek(EW[i], 1) / (ek(EW[i], 1).std() + 1e-12), nimf=1)[0] for i in range(I)], 0)
    imfs.append(first); r = x - first
    for k in range(2, K + 1):
        if len(np.flatnonzero(np.diff(np.sign(r)))) < 3:
            break
        eps = EPS0 * r.std()
        nxt = np.mean([emd(r + eps * ek(EW[i], k) / (ek(EW[i], k).std() + 1e-12), nimf=1)[0] for i in range(I)], 0)
        imfs.append(nxt); r = r - nxt
    return np.array(imfs)


def run(ctx):
    rng = np.random.default_rng(0)
    Xw, val = env_windows(ctx)
    nat = np.full(ctx.nw, np.nan); ev = np.zeros((ctx.nw, len(G))); has = np.zeros(ctx.nw, bool)
    f = np.fft.rfftfreq(4096, 1 / ENV_FS) * 60
    for i in range(0, ctx.nw, STEP):
        if not val[i].any():
            continue
        x = Xw[i][val[i]].mean(0); x = x - x.mean()
        modes = ceemdan(x, rng)
        cen = np.array([len(np.flatnonzero(np.diff(np.sign(m)))) / 2 / (len(m) / ENV_FS) * 60 for m in modes])
        k = _pick(modes, cen, ctx.cad[i], ctx.moving[i])
        if k is None:
            continue
        y = modes[k]
        P = np.abs(np.fft.rfft(y * np.hanning(len(y)), 4096)) ** 2
        nat[i] = G[np.argmax(np.interp(G, f, P))]
        d, _ = C.prep(y[:, None] - y.min() + 1e-3)
        ev[i] = C.acf_score(d)[0]; has[i] = True
    for i in range(ctx.nw):
        if i % STEP:
            ev[i] = ev[i - 1]; has[i] = has[i - 1]
    return Result(native=hold(nat, STEP), evidence=ev, has=has)


VARIANTS = {"F29_ceemdan": run}
