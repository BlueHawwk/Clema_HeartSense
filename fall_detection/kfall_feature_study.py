"""Does posture-change speed separate falls from the ADL false alarms? Subject-wise tune/test split."""
import sys
ROOT = sys.argv[1]
sys.argv = ["x", ROOT]
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
df = pd.read_csv("kfall_events.csv")
subjects = sorted(df["subject"].unique().tolist() + [])
# all subjects incl. ones with no events: take them from the file list
import glob, re
all_subj = sorted({int(re.search(r"SA(\d+)", p).group(1)) for p in glob.glob(ROOT + "/sensor_data/SA*")})
test = set(all_subj[2::3]); train = set(all_subj) - test
print(f"subjects: {len(all_subj)}  tune: {len(train)}  test: {len(test)} ->", sorted(test))
l1 = df[df.level == 1].copy()
fall_ev = l1[l1.in_window]
adl_ev = l1[~l1.is_fall]
feats = ["tilt_rate_dps", "tilt_at_impact_deg", "rise_time_s", "tilt_deg", "peak_g"]

def block(name, d):
    return {f: (round(float(d[f].median()), 1), round(float(d[f].quantile(.1)), 1), round(float(d[f].quantile(.9)), 1)) for f in feats}
tr_f = fall_ev[fall_ev.subject.isin(train)]; tr_a = adl_ev[adl_ev.subject.isin(train)]
print(f"\nTUNE subjects: fall events n={len(tr_f)}, ADL false-alarm events n={len(tr_a)}  (median, p10, p90)")
print(" falls:", block("f", tr_f)); print(" ADL FP:", block("a", tr_a))
print("\nAUC (falls vs ADL false alarms, tune subjects; 0.5 = no separation):")
for f in feats:
    x = pd.concat([tr_f[f], tr_a[f]]).fillna(5.0); y = np.r_[np.ones(len(tr_f)), np.zeros(len(tr_a))]
    print(f"  {f:20s} {roc_auc_score(y, x):.2f}")

import eval_kfall as ek
trials = pd.DataFrame([dict(subject=t["s"], task=t["t"], trial=t["r"], is_fall=t["fall"]) for t in ek.trials])

def pick(feat, grid, keep=0.99):
    best = grid[0]
    for thr in grid:
        if (tr_f[feat] >= thr).mean() >= keep:
            best = thr
    return best
thr_rate = pick("tilt_rate_dps", np.arange(0, 600, 5))
thr_tilt = pick("tilt_deg", np.arange(20, 100, 1))
print(f"\nchosen on tune subjects (keep >=99% of fall events):  tilt_rate >= {thr_rate} deg/s ;  tilt >= {thr_tilt} deg")
rules = {"current (tilt>=30)": (30, 0), f"tilt>={thr_tilt}": (thr_tilt, 0), f"rate>={thr_rate}": (30, thr_rate), f"tilt>={thr_tilt} & rate>={thr_rate}": (thr_tilt, thr_rate)}

def metrics(subjs, tmin, rmin):
    T = trials[trials.subject.isin(subjs)]
    nf, na = int(T.is_fall.sum()), int((~T.is_fall).sum())
    out = []
    for lvl in (1, 2):
        e = df[(df.level == lvl) & df.subject.isin(subjs) & (df.tilt_deg >= tmin) & (df.tilt_rate_dps >= rmin)]
        tp = e[e.in_window].groupby(["subject", "task", "trial"]).ngroups
        fp = e[~e.is_fall].groupby(["subject", "task", "trial"]).ngroups
        out.append((100 * tp / nf, 100 * (na - fp) / na, fp))
    return out, nf, na
for name, subjs in (("TUNE", train), ("TEST (held out)", test)):
    r0, nf, na = metrics(subjs, 0, 0)
    print(f"\n{name}: {nf} fall trials, {na} ADL trials")
    for rn, (tmin, rmin) in rules.items():
        (l1, l2), _, _ = metrics(subjs, tmin, rmin)
        print(f"  {rn:28s} L1 sens {l1[0]:5.1f}%  spec {l1[1]:5.1f}% (FP {l1[2]:3d})   | L2 sens {l2[0]:5.1f}%  spec {l2[1]:5.1f}% (FP {l2[2]})")
print("\nADL false-alarm events by task (all subjects, level 1): current vs tilt rule vs rate rule")
cur = adl_ev.groupby("task").size()
t_on = adl_ev[adl_ev.tilt_deg >= thr_tilt].groupby("task").size()
r_on = adl_ev[adl_ev.tilt_rate_dps >= thr_rate].groupby("task").size()
print(pd.DataFrame({"current": cur, f"tilt>={thr_tilt}": t_on, f"rate>={thr_rate}": r_on}).fillna(0).astype(int).T.to_string())
