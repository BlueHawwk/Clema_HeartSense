"""E13: v2 evaluation. DEV = LOSO-trained prior (honest w.r.t. the prior model, hyper-parameters chosen on DEV);
TEST (R05, R10) = 2nd access, prior trained on all DEV. Outputs a source flag per second:
'scg' (cadence dominance <= d_thr or at rest) vs 'activity' (prior active)."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
LAB = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(LAB))
from experiments import sct_lab as X
from src.methods import spectral_tracker as ST
from src.methods import physio_prior as PP
from src.evaluation import metrics as M

cfg = json.loads((LAB / "experiments/configs/final_sct_v2.json").read_text())
P = {k: tuple(v) if isinstance(v, list) else v for k, v in cfg["params"].items()}
pr = cfg["prior"]
allp = X.load_pre(10)
segs = {s.seg_id: s for s in X.segments()}
def ref(pre):
    s = segs[pre["seg_id"]]; i = np.clip(np.round((pre["t"] + X.lag() - s.t[0]) * 500).astype(int), 0, len(s.t) - 1)
    return s.polar[i]
dev = [p for p in allp if p["rec_id"] in X.DEV]
models = {}
def model_for(p):
    key = p["session"] if p["rec_id"] in X.DEV else "ALL_DEV"
    if key not in models:
        tr = [q for q in dev if q["session"] != key]
        models[key] = PP.fit(tr, [ref(q) for q in tr])
    return models[key]
rows = []
for p in allp:
    hss = model_for(p).predict(PP.features(p)[PP.FEATS])
    D = PP.cadence_dominance(p, P)
    L = np.exp(-0.5 * ((ST.GRID[None, :] - hss[:, None]) / pr["s_p"]) ** 2) + pr["floor"]
    act = D > pr["d_thr"]
    L[~act] = 1.0
    t, hr, conf = ST.estimate(p, P, L)
    rows.append(pd.DataFrame(dict(seg_id=p["seg_id"], rec_id=p["rec_id"], session=p["session"], t=t, hr=hr, conf=conf,
                                  source=np.where(act, "activity", "scg"), hss=hss, dom=D)))
est = pd.concat(rows, ignore_index=True)
df = M.attach_reference(est, X.segments(), X.lag())
df["split"] = np.where(df.rec_id.isin(X.TEST), "TEST(2nd access)", "DEV(LOSO prior)")
out = LAB / "results/reports"
T = []
for split, g in df.groupby("split"):
    for by in ("activity", "rec_id"):
        r = M.report(g, (by,)).rename(columns={by: "group"}); r.insert(0, "by", by); r.insert(0, "split", split); T.append(r)
    for src, gs in g.groupby("source"):
        r = M.report(gs, ("activity",)).rename(columns={"activity": "group"}); r.insert(0, "by", f"activity|source={src}"); r.insert(0, "split", split); T.append(r)
T = pd.concat(T, ignore_index=True); T.to_csv(out / "final_metrics_v2.csv", index=False)
pd.set_option("display.width", 220)
print(T[["split", "by", "group", "n_seconds", "mae", "within5", "within10", "bias", "pearson"]].round(2).to_string())
print("share of seconds flagged 'activity':", df.groupby("activity").source.apply(lambda s: round((s == "activity").mean(), 2)).to_dict())
X.log("FINAL_V2", "E13 v2 DEV(LOSO prior)+TEST 2nd access", cfg, M.report(df[df.split.str.startswith("TEST")], ("activity",)), split="TEST-2nd")
cc = []
for a, g in df.groupby("activity"):
    c = M.coverage_curve(g); c["activity"] = a; cc.append(c)
pd.concat(cc).to_csv(out / "coverage_curves_v2.csv", index=False)
recs = sorted(df.rec_id.unique())
fig, axs = plt.subplots(len(recs), 1, figsize=(16, 2.6 * len(recs)))
for ax, r in zip(axs, recs):
    d = df[df.rec_id == r]
    ax.plot(d.t, d.ref, "k", lw=1.5, label="Polar")
    for src, col in (("scg", "tab:green"), ("activity", "tab:orange")):
        e = d[d.source == src]; ax.scatter(e.t, e.hr, s=3, c=col, label=f"v2 ({src})")
    ax.set_ylim(40, 200); ax.set_title(f"{r} {d.activity.mode()[0]} [{d.split.iloc[0]}]", fontsize=9); ax.legend(loc="upper right", fontsize=7)
plt.tight_layout(); plt.savefig(LAB / "results/plots/final_traces_v2.png", dpi=60)
df.to_csv(LAB / "results/tables/e13_v2_estimates.csv", index=False)
