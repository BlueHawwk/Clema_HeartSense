"""Iteration-4 candidate algorithms (data-free DSP). Each: f(c, ctx) -> (F (nw,G), has). ctx caches shared maps.
Source of each idea is given in docs/ALGORITHM_CATALOG.md section J."""
from __future__ import annotations

import numpy as np
from scipy.signal import find_peaks

from src.bench import core as C

G = C.G


def _v4parts(c, ctx):
    if "v4" not in ctx:
        F0, has, per = C.channel_maps(c, ["rms_b20", "rms_b30"])
        F1, _, _ = C.channel_maps(c, ["mf"])
        ctx["v4"] = (F0, has, per, F1)
    return ctx["v4"]


def mixmf(c, ctx, F, has):
    return 0.7 * F + 0.3 * _v4parts(c, ctx)[3], has


# ---- A00 reference
def v4(c, ctx):
    F0, has, _, F1 = _v4parts(c, ctx)
    return 0.7 * F0 + 0.3 * F1, has


# ---- A01-A04 envelope types (PCG segmentation literature: Springer LR-HSMM features, Shannon energy)
def env_type(kind):
    def f(c, ctx):
        F, has, _ = C.channel_maps(c, [f"{kind}_b20", f"{kind}_b30"])
        return mixmf(c, ctx, F, has)
    f.__name__ = f"env_{kind}"
    return f


# ---- A05 filterbank with autogram-like band weighting (weights = periodicity strength away from cadence)
def fb_autogram(c, ctx):
    F, has, per = C.channel_maps(c, ["fb"])                   # per (nw, 24, G)
    mot, Ms = ctx["mot"]
    cad = G[np.argmax(Ms, 1)]
    near = np.zeros((len(F), len(G)), bool)
    for k in (0.5, 1, 2):
        near |= np.abs(G[None] - k * cad[:, None]) <= 0.1 * k * cad[:, None]
    near &= (mot > 0.3)[:, None]
    q = np.where(near[:, None, :], -np.inf, np.nan_to_num(per, nan=-np.inf)).max(axis=2)   # (nw,24)
    w = np.where(np.isfinite(q), np.maximum(q, 0) ** 2, 0)
    Fw = (np.nan_to_num(per) * w[..., None]).sum(1) / np.maximum(w.sum(1, keepdims=True), 1e-9)
    return mixmf(c, ctx, Fw, has)


# ---- A06 kurtogram-lite: per window keep the 3 filterbank channels with highest ACF kurtosis (Autogram idea)
def fb_kurt(c, ctx):
    X = c["fb"]
    out, has = [], []
    for a in C.win_starts(c):
        d, v = C.prep(X[a:a + C.W])
        ac = C.acf(d)[15:151]
        k = ((ac - ac.mean(0)) ** 4).mean(0) / (ac.var(0) ** 2 + 1e-12)
        k[~v] = -np.inf
        top = np.argsort(-k)[:3]
        S = C.acf_score(d[:, top])
        out.append(S.mean(0)); has.append(v.any())
    return mixmf(c, ctx, np.array(out), np.array(has))


# ---- A07 PCA first component of z envelopes (8 ch)
def pca1(c, ctx):
    X = np.concatenate([c["rms_b20"], c["rms_b30"]], axis=1)
    out, has = [], []
    for a in C.win_starts(c):
        d, v = C.prep(X[a:a + C.W])
        if not v.any():
            out.append(np.zeros(len(G))); has.append(False); continue
        z = d[:, v] / (d[:, v].std(0) + 1e-12)
        u, s, vt = np.linalg.svd(z, full_matrices=False)
        out.append(C.acf_score(z @ vt[0][:, None])[0]); has.append(True)
    return mixmf(c, ctx, np.array(out), np.array(has))


# ---- A08 periodic component analysis spectrum (Saul & Allen; Sameni): per lag, best channel combination
def pica(c, ctx):
    X = np.concatenate([c["rms_b20"], c["rms_b30"], c["mf"]], axis=1)
    L1 = np.round(C.LAG1).astype(int)
    out, has = [], []
    for a in C.win_starts(c):
        d, v = C.prep(X[a:a + C.W])
        if v.sum() < 2:
            out.append(np.zeros(len(G))); has.append(False); continue
        z = d[:, v] / (d[:, v].std(0) + 1e-12)
        C0 = z.T @ z / len(z)
        Ci = np.linalg.inv(C0 + 1e-3 * np.eye(len(C0)))
        cache = {}

        def lam(L):
            if L not in cache:
                Ct = z[:-L].T @ z[L:] / (len(z) - L)
                Ct = 0.5 * (Ct + Ct.T)
                cache[L] = float(np.max(np.linalg.eigvals(Ci @ Ct).real))
            return cache[L]
        sc = np.array([lam(L) for L in L1])
        sc2 = np.array([lam(L) for L in np.minimum(2 * L1, C.W - 1)])
        out.append(0.5 * sc + 0.5 * np.maximum(sc2, 0)); has.append(True)
    return mixmf(c, ctx, np.array(out), np.array(has))


# ---- A09 all axes (z + x,y) with quality weights
def xyz_q(c, ctx):
    F, has, per = C.channel_maps(c, ["rms_b20", "xy"])
    q = np.nan_to_num(np.nanmax(per, axis=2), nan=0)
    w = np.maximum(q, 0) ** 2
    Fw = (np.nan_to_num(per) * w[..., None]).sum(1) / np.maximum(w.sum(1, keepdims=True), 1e-9)
    return mixmf(c, ctx, Fw, has)


# ---- A10 Bayesian product fusion (independent channels): sum of channel scores instead of mean
def bayes_sum(c, ctx):
    F0, has, per, F1 = _v4parts(c, ctx)
    S = np.nansum(per, axis=1)
    return 0.7 * S / 3.0 + 0.3 * F1, has          # /3: keep emission scale comparable to ~3 effective channels


# ---- A11 harmonic NLS (Christensen et al.): sum of periodogram at k*f0, k=1..3 (white-noise ML)
def nls(c, ctx):
    X = np.concatenate([c["rms_b20"], c["rms_b30"]], axis=1)
    nfft = 8192
    f = np.fft.rfftfreq(nfft, 1 / C.ENV_FS) * 60
    hann = np.hanning(C.W)
    out, has = [], []
    for a in C.win_starts(c):
        d, v = C.prep(X[a:a + C.W])
        P = np.abs(np.fft.rfft(d * hann[:, None], nfft, axis=0)) ** 2
        P = P / (P.sum(0, keepdims=True) + 1e-30)
        J = sum(np.stack([np.interp(k * G, f, P[:, j]) for j in range(P.shape[1])]) for k in (1, 2, 3))
        out.append(J[v].mean(0) if v.any() else np.zeros(len(G))); has.append(v.any())
    F = np.array(out)
    F = F / (np.nanstd(F) + 1e-12) * 0.15            # global scale to ACF-score units
    return mixmf(c, ctx, F, np.array(has))


# ---- A12 harmonic MUSIC pseudo-spectrum (radar vital-sign literature) on the summed z envelope
def music(c, ctx, m=100, p=6):
    X = np.concatenate([c["rms_b20"], c["rms_b30"]], axis=1)
    n = np.arange(m)
    A = np.exp(-2j * np.pi * np.outer(n, G / 60 / C.ENV_FS))        # (m, G)
    A2 = np.exp(-2j * np.pi * np.outer(n, 2 * G / 60 / C.ENV_FS))
    out, has = [], []
    for a in C.win_starts(c):
        d, v = C.prep(X[a:a + C.W])
        if not v.any():
            out.append(np.zeros(len(G))); has.append(False); continue
        x = (d[:, v] / (d[:, v].std(0) + 1e-12)).mean(1)
        H = np.lib.stride_tricks.sliding_window_view(x, m)
        R = H.T @ H / len(H)
        w_, V = np.linalg.eigh(R)
        En = V[:, : m - p]
        ps = 1 / (np.sum(np.abs(En.T @ A) ** 2, 0) + 1e-12) + 0.5 / (np.sum(np.abs(En.T @ A2) ** 2, 0) + 1e-12)
        ps = np.log(ps)
        out.append(ps - ps.mean()); has.append(True)
    F = np.array(out)
    F = F / (np.nanstd(F) + 1e-12) * 0.15
    return mixmf(c, ctx, F, np.array(has))


# ---- A13 SSA (TROIKA): drop envelope components whose dominant frequency sits on gait harmonics, then ACF
def ssa(c, ctx, L=100, r=12):
    X = np.concatenate([c["rms_b20"], c["rms_b30"]], axis=1)
    mot, Ms = ctx["mot"]
    cadv = G[np.argmax(Ms, 1)]
    out, has = [], []
    for wi, a in enumerate(C.win_starts(c)):
        d, v = C.prep(X[a:a + C.W])
        if not v.any():
            out.append(np.zeros(len(G))); has.append(False); continue
        x = (d[:, v] / (d[:, v].std(0) + 1e-12)).mean(1)
        if mot[wi] > 0.3:
            K = len(x) - L + 1
            H = np.lib.stride_tricks.sliding_window_view(x, L)       # (K, L)
            U, s, Vt = np.linalg.svd(H, full_matrices=False)
            keep = np.zeros(len(x))
            cnt = np.zeros(len(x))
            fr = np.fft.rfftfreq(1024, 1 / C.ENV_FS) * 60
            for i in range(min(r, len(s))):
                # dominant frequency of the eigenvector
                fd = fr[np.argmax(np.abs(np.fft.rfft(Vt[i], 1024)))]
                if any(abs(fd - k * cadv[wi]) <= 0.1 * k * cadv[wi] for k in (0.5, 1, 2, 3)):
                    continue
                # anti-diagonal averaging of the kept rank-1 component
                for j in range(L):
                    keep[j:j + K] += s[i] * U[:, i] * Vt[i, j]
                    cnt[j:j + K] += 1
            x = np.where(cnt > 0, keep / np.maximum(cnt, 1), 0) if cnt.any() else x
        out.append(C.acf_score(x[:, None])[0]); has.append(True)
    return mixmf(c, ctx, np.array(out), np.array(has))


# ---- A14 multi-resolution windows 6/10/14 s
def multires(c, ctx):
    Fs, has = [], None
    for win in (300, 500, 700):
        idx = C.win_starts(c, win)
        X = np.concatenate([c["rms_b20"], c["rms_b30"]], axis=1)
        out, hh = [], []
        for a in idx:
            if a < 0:
                out.append(np.full(len(G), np.nan)); hh.append(False); continue
            d, v = C.prep(X[a:a + win])
            S = C.acf_score(d)
            out.append(S[v].mean(0) if v.any() else np.zeros(len(G))); hh.append(v.any())
        Fs.append(np.array(out))
        if win == 500:
            has = np.array(hh)
    F = np.nanmean(np.array(Fs), axis=0)
    return mixmf(c, ctx, F, has)


# ---- A15 beat events on matched-filter envelope + all-pairs inter-beat-interval histogram
def ibi(c, ctx):
    x = np.nan_to_num(c["mf"][:, 0])
    out, has = [], []
    lag = C.LAG1
    for a in C.win_starts(c):
        w = x[a:a + C.W]
        pk, _ = find_peaks(w, distance=int(0.28 * C.ENV_FS), prominence=np.percentile(w, 70) - np.median(w) + 1e-12)
        if len(pk) < 4:
            out.append(np.zeros(len(G))); has.append(False); continue
        dd = (pk[None, :] - pk[:, None])[np.triu_indices(len(pk), 1)]
        dd = dd[dd < 2.2 * C.ENV_FS]
        h1 = np.exp(-0.5 * ((dd[None, :] - lag[:, None]) / 1.0) ** 2).sum(1)
        h2 = np.exp(-0.5 * ((dd[None, :] - 2 * lag[:, None]) / 1.5) ** 2).sum(1)
        hh = np.exp(-0.5 * ((dd[None, :] - lag[:, None] / 2) / 1.0) ** 2).sum(1)
        expct = C.W / lag                                     # expected number of pairs at lag for a perfect train
        s = (0.5 * h1 + 0.5 * h2 - 0.3 * hh) / expct
        out.append(s); has.append(True)
    F = np.array(out)
    F = F / (np.nanstd(F) + 1e-12) * 0.15
    return 0.7 * _v4parts(c, ctx)[0] + 0.3 * F, _v4parts(c, ctx)[1]   # IBI replaces the matched-filter ACF part


# ---- A16 cross-sensor envelope cross-correlation (common cardiac periodicity between chest1 and chest2/device)
def xcorr(c, ctx):
    X = c["rms_b20"][:, :3]
    out, has = [], []
    lags = np.arange(C.W)
    for a in C.win_starts(c):
        d, v = C.prep(X[a:a + C.W])
        pairs = [(i, j) for i in range(3) for j in range(i + 1, 3) if v[i] and v[j]]
        if not pairs:
            out.append(np.zeros(len(G))); has.append(False); continue
        sc = []
        for i, j in pairs:
            Fi, Fj = np.fft.rfft(d[:, i], 2 * C.W), np.fft.rfft(d[:, j], 2 * C.W)
            cc = np.fft.irfft(Fi * np.conj(Fj))
            pos, neg = cc[:C.W], cc[::-1][:C.W]                 # lag +k and -k
            cs = 0.5 * (pos + np.concatenate([[cc[0]], neg[:-1]])) / (C.W - lags)
            cs = cs / (np.sqrt(np.sum(d[:, i] ** 2) * np.sum(d[:, j] ** 2)) / C.W + 1e-20)
            sc.append(0.5 * np.interp(C.LAG1, lags, cs) + 0.5 * np.maximum(np.interp(2 * C.LAG1, lags, cs, right=0), 0))
        out.append(np.mean(sc, 0)); has.append(True)
    F = 0.5 * _v4parts(c, ctx)[0] + 0.5 * np.array(out)
    return 0.7 * F + 0.3 * _v4parts(c, ctx)[3], _v4parts(c, ctx)[1]


DSP = {"A00_v4": v4, "A01_teo": env_type("teo"), "A02_hilbert": env_type("hil"), "A03_shannon": env_type("sha"),
       "A04_homomorphic": env_type("hom"), "A05_fb_autogram": fb_autogram, "A06_fb_kurtogram": fb_kurt,
       "A07_pca1": pca1, "A08_pica": pica, "A09_xyz_quality": xyz_q, "A10_bayes_sum": bayes_sum,
       "A11_harmonic_nls": nls, "A12_harmonic_music": music, "A13_ssa_gait_removal": ssa,
       "A14_multires": multires, "A15_ibi_histogram": ibi, "A16_cross_sensor_xcorr": xcorr}


# ================= hybrids (iteration 4b) =================
def _cache_algo(name):
    def f(c, ctx):
        key = "_" + name
        if key not in ctx:
            ctx[key] = DSP[name](c, ctx)
        return ctx[key]
    return f


def scaled(name, k):
    def f(c, ctx):
        F, has = _cache_algo(name)(c, ctx)
        return F * k, has
    return f


def avg(*names):
    def f(c, ctx):
        outs = [_cache_algo(n)(c, ctx) for n in names]
        return np.mean([o[0] for o in outs], 0), outs[0][1]
    return f


def shannon_pca(c, ctx):
    X = np.concatenate([c["sha_b20"], c["sha_b30"]], axis=1)
    out, has = [], []
    for a in C.win_starts(c):
        d, v = C.prep(X[a:a + C.W])
        if not v.any():
            out.append(np.zeros(len(G))); has.append(False); continue
        z = d[:, v] / (d[:, v].std(0) + 1e-12)
        u, s, vt = np.linalg.svd(z, full_matrices=False)
        S = np.vstack([C.acf_score(z @ vt[0][:, None]), C.acf_score(d[:, v])])
        out.append(0.5 * S[0] + 0.5 * S[1:].mean(0)); has.append(True)
    return mixmf(c, ctx, np.array(out), np.array(has))


def ibi_moving(c, ctx):
    """v4 at rest; in motion add the IBI-histogram evidence (A15 was best in marching)."""
    F4, has = _cache_algo("A00_v4")(c, ctx)
    Fi, _ = _cache_algo("A15_ibi_histogram")(c, ctx)
    mv = (ctx["mot"][0] > 0.3)[:, None]
    return np.where(mv, 0.5 * F4 + 0.5 * Fi, F4), has


DSP.update({
    "A22_shannon_pca": shannon_pca,
    "A23_pica_x0.5": scaled("A08_pica", 0.5),
    "A24_v4+pica": avg("A00_v4", "A08_pica"),
    "A25_shannon+pica": avg("A03_shannon", "A08_pica"),
    "A26_shannon+pca1+teo": avg("A03_shannon", "A07_pca1", "A01_teo"),
    "A27_autogram+pica": avg("A05_fb_autogram", "A08_pica"),
    "A28_v4_ibi_moving": ibi_moving,
    "A29_shannon+pca1+pica": avg("A03_shannon", "A07_pca1", "A08_pica"),
})
