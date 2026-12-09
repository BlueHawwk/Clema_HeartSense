"""Neural candidates (BeliefPPG-style: network -> distribution over 161 HR bins -> the SAME HMM tail).

A18 CNN1D  : raw 50 Hz windows (10 s) of 13 channels (z RMS 20-60 & 30-80 of 4 sensors, matched filter, 4 motion)
A19 CNN1D x v4 hybrid (product of likelihoods)
A20 MLP on ACF score maps (9 channels x 161 + motion spectrum) -> bins (learned fusion of DSP evidence)
Augmentation: time-stretch s in [0.75, 1.3] (window of 500*s samples resampled to 500 -> HR label * s),
amplitude jitter, random channel dropout. Training on Polar of the TRAINING days only (leave-one-day-out).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fnn

from src.bench import core as C

G = C.G
torch.set_num_threads(6)


def label(hr, sd=3.0):
    y = np.exp(-0.5 * ((G[None, :] - np.asarray(hr)[:, None]) / sd) ** 2)
    return y / y.sum(1, keepdims=True)


def raw_inputs(c):
    X = np.concatenate([c["rms_b20"], c["rms_b30"], c["mf"], c["low"]], axis=1).astype(np.float32)   # (m, 13)
    return X


def norm_window(w):
    w = w.copy()
    miss = np.isnan(w).mean(0) > 0.1
    w = np.nan_to_num(w)
    e = w[:, :9]
    e = e / (np.median(e, axis=0, keepdims=True) + 1e-6)
    e = np.minimum(e, 5.0) - 1.0
    lo = w[:, 9:]
    lo = (lo - lo.mean(0)) / (lo.std(0) + 0.05)
    out = np.concatenate([e, lo], axis=1)
    out[:, miss] = 0
    return out.T.astype(np.float32)                      # (13, 500)


class CNN(nn.Module):
    def __init__(self, cin=13, nb=len(G)):
        super().__init__()
        ch = [cin, 32, 48, 64, 64, 96]
        layers = []
        for i in range(5):
            layers += [nn.Conv1d(ch[i], ch[i + 1], 7, padding=3), nn.BatchNorm1d(ch[i + 1]), nn.ReLU(), nn.MaxPool1d(2)]
        self.f = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(ch[-1] * 15, 256), nn.ReLU(), nn.Linear(256, nb))

    def forward(self, x):
        h = self.f(x)                                    # (B, 96, 15)
        return self.head(h.flatten(1))


class MLP(nn.Module):
    def __init__(self, cin, nb=len(G)):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(cin, 512), nn.ReLU(), nn.Dropout(0.3), nn.Linear(512, 256), nn.ReLU(), nn.Linear(256, nb))

    def forward(self, x):
        return self.net(x)


def sample_windows(caches, refs_fn, n_per_epoch, rng, stretch=(0.75, 1.3)):
    """random (window, stretch) samples from the training caches; returns X (B,13,500), Y (B,161)."""
    X, Y = [], []
    while len(X) < n_per_epoch:
        c = caches[rng.integers(len(caches))]
        s = rng.uniform(*stretch) if stretch else 1.0
        L = int(round(C.W * s))
        m = len(c["t"])
        if m < L + 10:
            continue
        end = rng.integers(L, m)
        ref = c["polar"][max(0, end - 150)]                 # Polar 3 s before window end
        if not np.isfinite(ref):
            continue
        hr = ref * s
        if hr < 42 or hr > 198:
            continue
        w = c["_raw"][end - L:end]
        if s != 1.0:
            xi = np.linspace(0, L - 1, C.W)
            w = np.stack([np.interp(xi, np.arange(L), w[:, j]) for j in range(w.shape[1])], 1)
        w = norm_window(w)
        if rng.random() < 0.3:
            w[rng.integers(0, 9)] = 0                       # channel dropout
        w[:9] *= rng.uniform(0.8, 1.25)
        X.append(w); Y.append(label([hr])[0])
    return torch.tensor(np.array(X)), torch.tensor(np.array(Y), dtype=torch.float32)


def train_cnn(caches, epochs=25, n_per_epoch=6000, seed=0, stretch=(0.75, 1.3)):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    for c in caches:
        c["_raw"] = raw_inputs(c)
    m = CNN()
    opt = torch.optim.AdamW(m.parameters(), 1e-3, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    for ep in range(epochs):
        Xb, Yb = sample_windows(caches, None, n_per_epoch, rng, stretch)
        m.train()
        perm = torch.randperm(len(Xb))
        for i in range(0, len(Xb), 128):
            idx = perm[i:i + 128]
            loss = -(Yb[idx] * Fnn.log_softmax(m(Xb[idx]), 1)).sum(1).mean()
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()
    m.eval()
    return m


def cnn_probs(m, c):
    raw = raw_inputs(c)
    Xw = np.array([norm_window(raw[a:a + C.W]) for a in C.win_starts(c)])
    with torch.no_grad():
        P = torch.softmax(m(torch.tensor(Xw)), 1).numpy()
    return P


def acf_feature(c, ctx_maps):
    """per window: 9 channel ACF maps (z rms 20/30 x4 + mf) + motion spectrum -> flat vector."""
    per, mf, Ms = ctx_maps
    per = np.nan_to_num(per)                              # (nw, 8, G)
    return np.concatenate([per.reshape(len(per), -1), mf, Ms], axis=1).astype(np.float32)


def train_mlp(Xs, Ys, epochs=60, seed=0):
    torch.manual_seed(seed)
    X, Y = torch.tensor(np.concatenate(Xs)), torch.tensor(np.concatenate(Ys), dtype=torch.float32)
    m = MLP(X.shape[1])
    opt = torch.optim.AdamW(m.parameters(), 1e-3, weight_decay=1e-2)
    for ep in range(epochs):
        perm = torch.randperm(len(X)); m.train()
        for i in range(0, len(X), 256):
            idx = perm[i:i + 256]
            xb = X[idx] + 0.02 * torch.randn_like(X[idx])
            loss = -(Y[idx] * Fnn.log_softmax(m(xb), 1)).sum(1).mean()
            opt.zero_grad(); loss.backward(); opt.step()
    m.eval()
    return m
