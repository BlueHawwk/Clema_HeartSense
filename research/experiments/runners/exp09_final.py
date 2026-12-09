"""E09: FINAL. Freezes the configuration chosen by nested LOSO (experiments/configs/final_sct.json) and evaluates it ONCE
on the locked TEST recordings (R05, R10). Also: legacy on the same seconds, coverage curves, trace plots."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
LAB = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(LAB))
from experiments import sct_lab as X
from src.evaluation import metrics as M

cfg = json.loads((LAB / "experiments/configs/final_sct.json").read_text())
P, WIN = cfg["params"], cfg["win_s"]
P = {k: tuple(v) if isinstance(v, list) else v for k, v in P.items()}
out = LAB / "results/reports"; out.mkdir(parents=True, exist_ok=True)
pres = X.load_pre(WIN)
est = X.run(P, pres)
df = M.attach_reference(est, X.segments(), X.lag())
df["split"] = np.where(df.rec_id.isin(X.TEST), "TEST", "DEV")
leg = pd.read_csv(LAB / "results/baseline/legacy_estimates.csv")
leg = leg[leg.variant == "v3_default_c2"].assign(hr=lambda d: d.hr_display)
ldf = M.attach_reference(leg, X.segments(), X.lag()); ldf["split"] = np.where(ldf.rec_id.isin(X.TEST), "TEST", "DEV")
tabs = []
for name, d in (("SCT-ACF final", df), ("legacy v3", ldf)):
    for split in ("TEST", "DEV"):
        for by in ("activity", "rec_id"):
            r = M.report(d[d.split == split], (by,)).rename(columns={by: "group"})
            r.insert(0, "by", by); r.insert(0, "split", split); r.insert(0, "method", name); tabs.append(r)
T = pd.concat(tabs, ignore_index=True)
T.to_csv(out / "final_metrics.csv", index=False)
pd.set_option("display.width", 250)
print(T[(T.by == "activity") | (T.split == "TEST")][["method", "split", "by", "group", "n_seconds", "coverage", "mae", "rmse", "bias", "within5", "within10", "octave", "pearson", "loa_low", "loa_high"]].round(2).to_string())
X.log("FINAL_TEST", "E09 locked test evaluation", P, M.report(df[df.split == "TEST"], ("activity",)), split="TEST")
# coverage curves per activity (abstention by posterior confidence)
cc = []
for a, g in df.groupby("activity"):
    c = M.coverage_curve(g); c["activity"] = a; cc.append(c)
cc = pd.concat(cc); cc.to_csv(out / "coverage_curves.csv", index=False)
print(cc.pivot(index="coverage", columns="activity", values="mae").round(1).to_string())
# traces
recs = sorted(df.rec_id.unique())
fig, axs = plt.subplots(len(recs), 1, figsize=(16, 2.6 * len(recs)))
for ax, r in zip(axs, recs):
    d, l = df[df.rec_id == r], ldf[ldf.rec_id == r]
    ax.plot(d.t, d.ref, "k", lw=1.5, label="Polar (lag -3 s)")
    ax.plot(l.t, l.hr, color="tab:red", lw=0.8, alpha=0.7, label="legacy v3")
    ax.scatter(d.t, d.hr, c=d.conf, cmap="viridis", s=3, vmin=0, vmax=1, label="SCT-ACF (colour = confidence)")
    ax.set_ylim(40, 200); ax.set_title(f"{r} [{'TEST' if r in X.TEST else 'DEV'}] {d.activity.mode()[0]}", fontsize=9)
    ax.legend(loc="upper right", fontsize=7)
plt.tight_layout(); plt.savefig(LAB / "results/plots/final_traces.png", dpi=60)
