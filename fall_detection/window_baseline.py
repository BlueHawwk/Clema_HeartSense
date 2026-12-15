"""
window_baseline.py - stage 2 baseline: orientation-free features + a simple classifier, tested on held-out SisFall subjects.
Does simulated fall data transfer to real falls?

Features per 3 s window (100 Hz, g): peak of the 20 Hz norm, unfiltered peak, free-fall depth before the hit, tilt between the
resting vector before and after, motion 1-2 s after, |resting norm - 1 g|, motion before.
Settings (all tested on SisFall held-out subjects: real falls + real ADL, waist sensor)
  A  real       : SisFall train subjects (falls + ADL) + MHEALTH train ADL
  B  sim+ADL    : simulated falls (back sensor) + real ADL only (SisFall train + MHEALTH train); no real fall seen
  C  real + sim : A + simulated falls
  "-pk" variants drop the two absolute peak features (the sim peaks are not calibrated).
Chest check: the score threshold that keeps 90 % of the held-out SisFall falls is applied to held-out MHEALTH chest windows
(only non-falls there) and the share above it is reported.

Usage: python3 window_baseline.py windows_public.npz
"""
import sys

import numpy as np
from scipy.signal import butter, sosfilt
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

d = np.load(sys.argv[1] if len(sys.argv) > 1 else "windows_public.npz")
X, y, peak, subj, src = d["X"], d["y"], d["peak_g"], d["subject"], d["source"]
keep = y >= 0
X, y, peak, subj, src = X[keep], y[keep], peak[keep], subj[keep], src[keep]
SOS = butter(2, 20.0, fs=100, output="sos")


def feats(X):
    n = np.linalg.norm(sosfilt(SOS, X, axis=1), axis=2)
    raw = np.linalg.norm(X, axis=2)
    pre = X[:, :30].mean(1); post = X[:, 250:].mean(1)
    cosang = (pre * post).sum(1) / (np.linalg.norm(pre, axis=1) * np.linalg.norm(post, axis=1) + 1e-9)
    tilt = np.degrees(np.arccos(np.clip(cosang, -1, 1)))
    return np.column_stack([
        n[:, 100:130].max(1), raw[:, 100:130].max(1), n[:, 40:100].min(1), tilt,
        X[:, 200:].std(1).sum(1), np.abs(raw[:, 250:].mean(1) - 1.0), X[:, :50].std(1).sum(1),
    ])


F = feats(X)
SIS_TEST = ["SA02", "SA05", "SA08", "SA11", "SA14", "SA17", "SA20", "SA23", "SE02", "SE05", "SE08", "SE11", "SE14"]
MH_TEST = ["MH02", "MH05", "MH08"]
is_sis, is_mh, sim = src == "sisfall", src == "mhealth", src == "sim"
test = is_sis & np.isin(subj, SIS_TEST)
tr_sis = is_sis & ~test
test_mh = is_mh & np.isin(subj, MH_TEST)
tr_mh = is_mh & ~test_mh
NOPK = [2, 3, 4, 5, 6]
out = []


def P(s=""):
    print(s)
    out.append(s)


def recall_at_fpr(score, yy, fpr):
    neg = np.sort(score[yy == 0])
    t = neg[int(np.ceil((1 - fpr) * len(neg))) - 1]
    return float((score[yy == 1] > t).mean())


def run(name, train, mk, cols, m, mh_m):
    model = mk()
    model.fit(F[train][:, cols], y[train])
    ts = test & m
    s = model.predict_proba(F[ts][:, cols])[:, 1]
    yt = y[ts]
    t90 = np.quantile(s[yt == 1], 0.10)                      # keeps 90 % of the held-out real falls
    chest = model.predict_proba(F[test_mh & mh_m][:, cols])[:, 1]
    P(f"    {name:20s} AUC {roc_auc_score(yt, s):.3f} | recall at 1% / 5% false: {recall_at_fpr(s, yt, .01):.2f} / {recall_at_fpr(s, yt, .05):.2f}"
      f" | chest windows above the 90%-recall threshold: {np.mean(chest > t90):.1%} (n={len(chest)})")


P(f"train: sisfall {tr_sis.sum()} windows (falls {np.sum(y[tr_sis]==1)}), mhealth {tr_mh.sum()}, sim falls {sim.sum()}")
P(f"test : sisfall {test.sum()} (falls {np.sum(y[test]==1)}, non-fall {np.sum(y[test]==0)}), mhealth chest {test_mh.sum()} (non-fall)")
ALL = list(range(F.shape[1]))
for thr in (1.6, 1.9, 2.5):
    m = peak >= thr
    yt = y[test]
    fall_all, neg_all = np.sum(yt == 1), np.sum(yt == 0)
    p1, p0 = np.sum(y[test & m] == 1), np.sum(y[test & m] == 0)
    P(f"\nStage-1 trigger {thr} g: passes {p1}/{fall_all} fall windows ({p1/fall_all:.0%}) and {p0}/{neg_all} non-fall windows ({p0/neg_all:.0%})")
    mh_m = peak >= thr
    lr = lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, class_weight="balanced"))
    gb = lambda: HistGradientBoostingClassifier(max_depth=3, max_iter=150, learning_rate=0.08)
    for mname, mk in (("logreg", lr), ("boosted trees", gb)):
        P(f"  {mname}")
        A = (tr_sis | tr_mh) & m
        B = ((tr_sis | tr_mh) & (y == 0) & m) | (sim & m)
        C = A | (sim & m)
        run("A real", A, mk, ALL, m, mh_m)
        run("B sim falls + real ADL", B, mk, ALL, m, mh_m)
        run("C real + sim", C, mk, ALL, m, mh_m)
        run("A real -pk", A, mk, NOPK, m, mh_m)
        run("B sim+ADL -pk", B, mk, NOPK, m, mh_m)
        run("C real+sim -pk", C, mk, NOPK, m, mh_m)
import os
os.makedirs("results", exist_ok=True)
open("results/window_baseline.txt", "w").write("\n".join(out) + "\n")
