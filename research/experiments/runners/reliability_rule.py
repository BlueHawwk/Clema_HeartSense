"""Iteration 7: can the 'reliable' flag cover more time at the same trustworthiness?

Target: a second is 'good' if |hr - Polar| <= 5 BPM. v6 rule R0 = (dominance <= 0.6) & (conf >= 0.35).
Candidates use only quantities the live engine has (no labels, no person data):
  conf, conf_a (tracker without the activity prior), D, Ehr (evidence at the estimate), Emax, raw_agree (evidence argmax
  within 4 BPM of the estimate), ab_agree (both trackers within 3 BPM), stab (|hr - hr 5 s earlier|), moving, mot.
  R1  rule: R0  or  (conf >= 0.2 and D <= 0.6 and stab <= s and raw_agree)          s chosen on the selection set
  R2  logistic regression on the features above, trained on the selection set (DEV + NEW); threshold chosen so that
      the share of good seconds among reliable ones on the selection set equals that of R0. Leave-one-recording-out
      inside the selection set; final model on all of it.
Selection set = DEV + NEW; TEST (R05, R10) and LIVE (R17) are held out. Writes results/tables/full/reliability_rule.csv.
"""
import pickle, sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
LAB = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(LAB)); sys.path.insert(0, str(LAB / "experiments/runners"))
import transitions_tune as T
warnings.simplefilter("ignore")
FEATS = ["conf", "conf_a", "D", "Ehr", "Emax", "raw_agree", "ab_agree", "stab", "moving", "mot"]


def table(p=None):
    E = pickle.load(open(T.CACHE, "rb"))
    d = T.run(E, p or {})
    d["mot"] = np.concatenate([x["mot"] for x in E.values()])
    d["stab"] = d.groupby("seg_id").hr.transform(lambda h: (h - h.shift(5)).abs()).fillna(0)
    for f in ("raw_agree", "ab_agree", "moving"):
        d[f] = d[f].astype(float)
    return d.dropna(subset=["ref", "hr"])


def summary(d, rel, name):
    rows = []
    for g, m in (("SEL (DEV+NEW)", d.rec_id.isin(T.SEL_DEV + T.NEW)), ("NEW", d.rec_id.isin(T.NEW)),
                 ("TEST R05+R10", d.rec_id.isin(["R05", "R10"])), ("LIVE R17", d.rec_id == "R17")):
        r = rel[m]; e = d.e[m]
        rows.append(dict(rule=name, group=g, share_reliable=round(r.mean(), 3), mae_reliable=round(e[r].mean(), 2),
                         good_among_reliable=round((e[r] <= 5).mean(), 3)))
    return rows


def main():
    d = table()
    S = d.rec_id.isin(T.SEL_DEV + T.NEW).to_numpy()
    y = (d.e <= 5).to_numpy()
    R0 = ((d.D <= 0.6) & (d.conf >= 0.35)).to_numpy()
    target = y[S & R0].mean()
    rows = summary(d, R0, "R0 v6")
    # R1: pick s on the selection set: largest coverage with good share >= target
    best = None
    for s in (1, 2, 3, 4, 6):
        for cmin in (0.15, 0.2, 0.25):
            r = R0 | ((d.conf >= cmin) & (d.D <= 0.6) & (d.stab <= s) & (d.raw_agree > 0)).to_numpy()
            if y[S & r].mean() >= target - 0.005 and (best is None or r[S].mean() > best[0]):
                best = (r[S].mean(), s, cmin, r)
    rows += summary(d, best[3], f"R1 v6 or stable (stab<={best[1]}, conf>={best[2]})")
    # R2: logistic regression
    X = d[FEATS].to_numpy(float)
    oof = np.full(len(d), np.nan)
    sel_recs = d.rec_id[S].unique()
    for r in sel_recs:
        tr = S & (d.rec_id != r).to_numpy(); te = (d.rec_id == r).to_numpy()
        m = LogisticRegression(max_iter=2000, C=1.0).fit(X[tr], y[tr]); oof[te] = m.predict_proba(X[te])[:, 1]
    thr = min(t for t in np.linspace(0.3, 0.95, 131) if y[S & (oof >= t)].mean() >= target)
    model = LogisticRegression(max_iter=2000, C=1.0).fit(X[S], y[S])
    p = model.predict_proba(X)[:, 1]
    p_eval = np.where(S, oof, p)                     # selection set: out-of-fold; held-out: final model
    rows += summary(d, p_eval >= thr, f"R2 logistic (thr {thr:.2f}; selection set out-of-fold)")
    R = pd.DataFrame(rows)
    R.to_csv(LAB / "results/tables/full/reliability_rule.csv", index=False)
    print("target good share among reliable (R0 on selection set):", round(target, 3))
    print(R.to_string(index=False))
    print("logistic coefficients (standardised order as FEATS):", dict(zip(FEATS, np.round(model.coef_[0], 3))), "intercept", round(model.intercept_[0], 3))
    pickle.dump(dict(model=model, thr=thr, feats=FEATS), open(LAB / "data/processed/full/reliability_lr.pkl", "wb"))


if __name__ == "__main__":
    main()
