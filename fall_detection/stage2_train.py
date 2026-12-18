"""
stage2_train.py - final stage-2 model: logistic regression on the 7 features of stage2_features.py.

Data: windows cut at the 1.9 g stage-1 trigger (build_public_windows.py --thr 1.9) from SisFall (waist), MHEALTH (chest,
non-falls) and simulated falls (back sensor). Fixed subject split for the honest numbers (same subjects as window_baseline.py).

1. Operating point: the score threshold is taken from 5-fold subject-wise cross-validation scores on the TRAIN subjects only:
   the score above which only --fpr of the non-fall windows lie (default 1 %).
2. Honest estimate: a model trained on the train subjects only is tested on the held-out subjects with that fixed threshold.
   Reported: share of falls accepted, end-to-end share of fall TRIALS caught (stage 1 + stage 2), false alarms per hour by activity.
3. Shipping model: refit on all windows, threshold again from 5-fold subject-wise cross-validation; written to stage2_model.h / .json.

Usage: python3 stage2_train.py windows_1p9.npz [--fpr 0.01]
"""
import argparse
import json
import os

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

import public_stage1 as P
import stage2_features as SF

ap = argparse.ArgumentParser()
ap.add_argument("npz")
ap.add_argument("--fpr", type=float, default=0.01)
ap.add_argument("--out", default="results/stage2_final.txt")
ap.add_argument("--exclude", default="", help="comma list of ADL task codes left out of training and evaluation, e.g. D13,D14")
a = ap.parse_args()

d = np.load(a.npz)
X, y, subj, src, task = d["X"], d["y"], d["subject"], d["source"], d["task"]
EXC = [t for t in a.exclude.split(",") if t]
keep = (y >= 0) & ~np.isin(d["task"], EXC)
X, y, subj, src, task = X[keep], y[keep], subj[keep], src[keep], task[keep]
F = SF.features(X)
SIS_TEST = ["SA02", "SA05", "SA08", "SA11", "SA14", "SA17", "SA20", "SA23", "SE02", "SE05", "SE08", "SE11", "SE14"]
MH_TEST = ["MH02", "MH05", "MH08"]
test = ((src == "sisfall") & np.isin(subj, SIS_TEST)) | ((src == "mhealth") & np.isin(subj, MH_TEST))
train = ~test
out = []


def P_(s=""):
    print(s)
    out.append(s)


def fit(Ftr, ytr):
    sc = StandardScaler().fit(Ftr)
    lr = LogisticRegression(max_iter=5000, class_weight="balanced").fit(sc.transform(Ftr), ytr)
    return sc, lr


def logit(sc, lr, Fx):
    return sc.transform(Fx) @ lr.coef_[0] + lr.intercept_[0]


def oof_threshold(Fm, ym, gm, fpr):
    s = np.zeros(len(ym))
    for tr, te in GroupKFold(n_splits=5).split(Fm, ym, gm):
        sc, lr = fit(Fm[tr], ym[tr])
        s[te] = logit(sc, lr, Fm[te])
    neg = np.sort(s[ym == 0])
    return float(neg[int(np.ceil((1 - fpr) * len(neg))) - 1]), s


# ---- honest estimate ---------------------------------------------------------------------------------------------
sc, lr = fit(F[train], y[train])
s_te = logit(sc, lr, F[test])
yt = y[test]
P_(f"left out of training and evaluation: {EXC or None}")
P_(f"windows (stage-1 trigger {float(d['thr']):.1f} g): train {train.sum()} (falls {np.sum(y[train]==1)}), test {test.sum()} (falls {np.sum(yt==1)}, non-fall {np.sum(yt==0)})")
P_(f"held-out AUC (windows that passed stage 1): {roc_auc_score(yt, s_te):.3f}")

fall_trials_test = int(np.isin(d["fall_trial_subject"], SIS_TEST).sum())
hs, ht, hv = d["hours_subject"], d["hours_task"], d["hours_value"]
hk = ~np.isin(ht, EXC)
hs, ht, hv = hs[hk], ht[hk], hv[hk]
test_sub = np.array([(s in SIS_TEST) or (s in MH_TEST) for s in hs])
P_(f"\nOperating point sweep (threshold from cross-validation on train subjects; applied to held-out subjects)")
P_(f"{'target false rate':>18s} {'stage 2 recall':>15s} {'end-to-end recall':>18s} {'false rate (test)':>18s} {'alarms/h chest':>15s} {'alarms/h waist':>15s}")
H_mh = hv[test_sub & np.array([t.startswith('L') for t in ht])].sum()
H_sis = hv[test_sub & np.array([t.startswith('D') for t in ht])].sum()
for fpr in (0.005, 0.01, 0.02, 0.05):
    thr, _ = oof_threshold(F[train], y[train], subj[train], fpr)
    acc = s_te > thr
    rec = acc[yt == 1].mean()
    e2e = acc[yt == 1].sum() / fall_trials_test
    fa = acc[yt == 0].mean()
    fa_mh = np.sum(acc & (yt == 0) & (src[test] == "mhealth")) / H_mh
    fa_sis = np.sum(acc & (yt == 0) & (src[test] == "sisfall")) / H_sis
    P_(f"{fpr:18.3f} {rec:15.2f} {e2e:18.2f} {fa:18.3f} {fa_mh:15.1f} {fa_sis:15.1f}")

thr_op, _ = oof_threshold(F[train], y[train], subj[train], a.fpr)
acc = s_te > thr_op
P_(f"\nChosen operating point: target false rate {a.fpr:.1%} -> logit threshold {thr_op:.3f}")
P_(f"  falls accepted by stage 2: {acc[yt == 1].mean():.1%} of {np.sum(yt == 1)} fall windows; end to end (stage 1 + 2): {acc[yt == 1].sum()}/{fall_trials_test} fall trials = {acc[yt == 1].sum() / fall_trials_test:.1%}")
P_("\nFalse alarms per hour on held-out subjects, by activity (stage 1 wake-ups per hour -> accepted by stage 2 as a fall)")
P_(f"{'activity':34s} {'hours':>6s} {'wake-ups/h':>11s} {'false alarms/h':>15s}")
ts, tt, tsrc = subj[test], task[test], src[test]
for code in sorted(set(tt[yt == 0])):
    m_h = test_sub & (ht == code)
    H = hv[m_h].sum()
    if H <= 0:
        continue
    m = (tt == code) & (yt == 0)
    name = P.SIS_ADL.get(code, "") if code.startswith("D") else P.MH.get(int(code[1:]), "")
    P_(f"{code + ' ' + name:34s} {H:6.2f} {m.sum() / H:11.1f} {np.sum(acc & m) / H:15.1f}")

# ---- shipping model ----------------------------------------------------------------------------------------------
thr_all, _ = oof_threshold(F, y, subj, a.fpr)
sc, lr = fit(F, y)
coef = (lr.coef_[0]).astype(np.float64)
P_(f"\nShipping model (all windows, threshold {thr_all:.3f} from 5-fold subject-wise cross-validation)")
for nme, m_, s_, c_ in zip(SF.NAMES, sc.mean_, sc.scale_, coef):
    P_(f"  {nme:20s} mean {m_:9.4f}  scale {s_:9.4f}  coef {c_:8.4f}")
P_(f"  intercept {lr.intercept_[0]:.4f}")

sos = SF.SOS[0]
os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
open(a.out, "w").write("\n".join(out) + "\n")


def arr(v):
    return "{" + ", ".join(f"{float(x):.9g}f" for x in v) + "}"


hdr = f"""/* stage2_model.h - generated by stage2_train.py, do not edit.
 * Stage-2 fall classifier: logistic regression on the 7 features of stage2.h.
 * Trained on SisFall (waist) + MHEALTH (chest) + simulated falls, windows cut at the {float(d['thr']):.1f} g stage-1 trigger.
 * Operating point: target false rate {a.fpr:.1%} on non-fall windows (subject-wise cross-validation).
 * NOT tuned on the vest: retrain on vest recordings before relying on it. */
#ifndef STAGE2_MODEL_H
#define STAGE2_MODEL_H
#define S2_WIN_LEN 300
#define S2_TRIGGER_IDX 100
#define S2_NFEAT 7
/* 2nd-order Butterworth low-pass, 20 Hz at fs = 100 Hz, direct form II transposed (a0 = 1) */
static const float S2_B[3] = {arr(sos[:3])};
static const float S2_A[2] = {arr(sos[4:6])};
static const float S2_MEAN[S2_NFEAT] = {arr(sc.mean_)};
static const float S2_SCALE[S2_NFEAT] = {arr(sc.scale_)};
static const float S2_COEF[S2_NFEAT] = {arr(coef)};
static const float S2_INTERCEPT = {float(lr.intercept_[0]):.9g}f;
static const float S2_THR_LOGIT = {thr_all:.9g}f;   /* fall if logit > threshold */
#endif
"""
open("stage2_model.h", "w").write(hdr)
json.dump({"features": SF.NAMES, "mean": sc.mean_.tolist(), "scale": sc.scale_.tolist(), "coef": coef.tolist(),
           "intercept": float(lr.intercept_[0]), "threshold_logit": thr_all, "stage1_threshold_g": float(d["thr"]),
           "target_false_rate": a.fpr, "sos": SF.SOS[0].tolist()}, open("stage2_model.json", "w"), indent=1)
print("\nwrote stage2_model.h, stage2_model.json,", a.out)
