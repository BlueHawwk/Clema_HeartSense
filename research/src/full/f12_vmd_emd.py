"""Mode decomposition of the cardiac envelope: VMD (Dragomiretskiy K, Zosso D. Variational mode decomposition.
IEEE TSP 62(3):531-544, 2014) and EMD (Huang NE et al. Proc R Soc A 454:903-995, 1998), both implemented here.

VMD (Algorithm 2 of the paper, ADMM in the Fourier domain): K = 5 modes, alpha = 2000, tau = 0 (noise-tolerant),
DC = no, centre frequencies initialised uniformly, tol = 1e-7, mirror extension of the signal (as in the reference
code), max 300 iterations.
EMD: cubic-spline envelopes of extrema (mirror at the ends), sifting stopped by the Cauchy criterion SD < 0.2 or 10
sifts, up to 6 IMFs.
Use (as in VMD/EMD-based BCG/SCG heart-rate work): decompose the 10 s chest envelope (50 Hz), every 2 s; the cardiac
mode is the mode whose centre (VMD) / mean instantaneous (EMD, zero-crossing) frequency lies in 40-200 bpm and which
is farthest from the step cadence harmonics while moving, ties -> largest energy. HR = 60 x its spectral peak
(native). Evidence = ACF score of the cardiac mode (common tail).
"""
from __future__ import annotations

import numpy as np
from scipy.interpolate import CubicSpline

from src.full.common import ENV_FS, G, Result, env_windows, hold, zscore_map
from src.bench import core as C

SOURCE = "Dragomiretskiy & Zosso 2014 (VMD); Huang et al. 1998 (EMD)"
STEP = 2


def vmd(f, K=5, alpha=2000.0, tau=0.0, tol=1e-7, iters=300):
    T = len(f)
    fm = np.concatenate([f[T // 2 - 1::-1], f, f[:T // 2 - 1:-1]])
    Tm = len(fm)
    freqs = np.arange(Tm) / Tm - 0.5
    fh = np.fft.fftshift(np.fft.fft(fm)); fh[: Tm // 2] = 0
    u = np.zeros((K, Tm), complex)
    om = (0.5 / K) * np.arange(K)
    lam = np.zeros(Tm, complex)
    for _ in range(iters):
        u_old = u.copy()
        for k in range(K):
            rest = u.sum(0) - u[k]
            u[k] = (fh - rest - lam / 2) / (1 + alpha * (freqs - om[k]) ** 2)
            half = slice(Tm // 2, Tm)
            p = np.abs(u[k, half]) ** 2
            om[k] = (freqs[half] @ p) / (p.sum() + 1e-30)
        lam = lam + tau * (u.sum(0) - fh)
        if np.sum(np.abs(u - u_old) ** 2) / (np.sum(np.abs(u_old) ** 2) + 1e-30) < tol:
            break
    uh = np.zeros((K, Tm), complex)
    uh[:, Tm // 2:] = u[:, Tm // 2:]
    uh[:, 1:Tm // 2 + 1] = np.conj(u[:, Tm:Tm // 2 - 1:-1]) if Tm % 2 == 0 else np.conj(u[:, Tm - 1:Tm // 2 - 1:-1])[:, :Tm // 2]
    uh[:, 0] = np.conj(uh[:, -1])
    modes = np.real(np.fft.ifft(np.fft.ifftshift(uh, axes=1), axis=1))
    return modes[:, T // 2:T // 2 + T], om * ENV_FS * 60          # modes, centre bpm


def _env(x, idx):
    if len(idx) < 2:
        return None
    t = np.concatenate([[-idx[0]], idx, [2 * (len(x) - 1) - idx[-1]]])
    v = np.concatenate([[x[idx[0]]], x[idx], [x[idx[-1]]]])
    return CubicSpline(t, v)(np.arange(len(x)))


def emd(x, nimf=6, max_sift=10, sd_stop=0.2):
    r = x.copy(); imfs = []
    for _ in range(nimf):
        h = r.copy()
        for _ in range(max_sift):
            mx = np.flatnonzero((h[1:-1] > h[:-2]) & (h[1:-1] >= h[2:])) + 1
            mn = np.flatnonzero((h[1:-1] < h[:-2]) & (h[1:-1] <= h[2:])) + 1
            up, lo = _env(h, mx), _env(h, mn)
            if up is None or lo is None:
                break
            m = (up + lo) / 2
            sd = np.sum(m ** 2) / (np.sum(h ** 2) + 1e-30)
            h = h - m
            if sd < sd_stop:
                break
        imfs.append(h); r = r - h
        if len(np.flatnonzero(np.diff(np.sign(r)))) < 3:
            break
    return np.array(imfs)


def _pick(modes, centres, cad, moving):
    best, score = None, -np.inf
    for k in range(len(modes)):
        c = centres[k]
        if not 40 <= c <= 200:
            continue
        pen = 0.0
        if moving:
            pen = -min(abs(c - h * cad) / (h * cad) for h in (0.5, 1, 2))
        s = pen * 10 + np.log(np.sum(modes[k] ** 2) + 1e-30)
        if s > score:
            score, best = s, k
    return best


def run(ctx, kind="vmd"):
    Xw, val = env_windows(ctx)
    nat = np.full(ctx.nw, np.nan); ev = np.zeros((ctx.nw, len(G))); has = np.zeros(ctx.nw, bool)
    f = np.fft.rfftfreq(4096, 1 / ENV_FS) * 60
    for i in range(0, ctx.nw, STEP):
        if not val[i].any():
            continue
        x = Xw[i][val[i]].mean(0)
        x = x - x.mean()
        if kind == "vmd":
            modes, cen = vmd(x)
        else:
            modes = emd(x)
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


VARIANTS = {"F12_vmd": lambda c: run(c, "vmd"), "F12b_emd": lambda c: run(c, "emd")}
