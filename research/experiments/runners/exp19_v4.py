"""E19: SCT-ACF v4 (person-independent): v1 + generic matched-filter template evidence (lambda 0.3) + constant
self-calibrated prior under cadence dominance. Final tables, coverage curves, traces."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
LAB = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(LAB))
src = (LAB / "experiments/runners/exp18_template.py").read_text(encoding="utf-8").split(chr(10) + "rows = []" + chr(10) + "for kind")[0]
g = {"__file__": str(LAB / "experiments/runners/exp18_template.py")}; exec(compile(src, "e18", "exec"), g)
X, M = g["X"], g["M"]
rd, rt, df = g["run"]("generic", 0.3, True)
cfg = {"name": "SCT-ACF v4 (person-independent)", "base": "final_sct.json params, beta_move 1.0",
       "template": {"kind": "generic (mean of other sessions' self-templates)", "lambda": 0.3, "band": [20, 60], "sensors": "z of chest1, chest2, device"},
       "prior": {"type": "constant 110 bpm + causal self-calibrated offset", "s_p": 25, "d_thr": 0.7},
       "learned_from_polar": "nothing (template shape is learned without Polar; tracker/penalty constants chosen on DEV)"}
json.dump(cfg, open(LAB / "experiments/configs/final_sct_v4.json", "w"), indent=1)
df["split"] = np.where(df.rec_id.isin(X.TEST), "TEST(4th access)", "DEV")
df.to_csv(LAB / "results/tables/e19_v4_estimates.csv", index=False)
T = []
for sp, gg in df.groupby("split"):
    for by in ("activity", "rec_id"):
        r = M.report(gg, (by,)).rename(columns={by: "group"}); r.insert(0, "by", by); r.insert(0, "split", sp); T.append(r)
T = pd.concat(T); T.to_csv(LAB / "results/reports/final_metrics_v4.csv", index=False)
pd.set_option("display.width", 220)
print(T[["split", "by", "group", "n_seconds", "mae", "rmse", "bias", "within5", "within10", "pearson"]].round(2).to_string())
cc = []
for a, gg in df[df.split == "DEV"].groupby("activity"):
    c = M.coverage_curve(gg, np.array([0.3, 0.5, 0.7, 0.9, 1.0])); c["activity"] = a; cc.append(c)
cc = pd.concat(cc); cc.to_csv(LAB / "results/reports/coverage_curves_v4.csv", index=False)
print(cc.pivot(index="coverage", columns="activity", values="mae").round(1).to_string())
print(cc.pivot(index="coverage", columns="activity", values="within5").round(2).to_string())
X.log("V4_person_independent", "E19 v4 final", cfg, rd, dict(score2=X.score2(rd)))
recs = sorted(df.rec_id.unique()); leg = pd.read_csv(LAB / "results/baseline/legacy_estimates.csv"); leg = leg[leg.variant == "v3_default_c2"]
fig, axs = plt.subplots(len(recs), 1, figsize=(16, 2.6 * len(recs)))
for ax, r in zip(axs, recs):
    d = df[df.rec_id == r]; l = leg[leg.rec_id == r]
    ax.plot(d.t, d.ref, "k", lw=1.5, label="Polar"); ax.plot(l.t, l.hr_display, color="tab:red", lw=0.7, alpha=0.6, label="legacy")
    ax.scatter(d.t, d.hr, c=d.conf, cmap="viridis", s=3, vmin=0, vmax=1, label="v4 (colour=confidence)")
    ax.set_ylim(40, 200); ax.set_title(f"{r} {d.activity.mode()[0]} [{d.split.iloc[0]}]", fontsize=9); ax.legend(loc="upper right", fontsize=7)
plt.tight_layout(); plt.savefig(LAB / "results/plots/final_traces_v4.png", dpi=60)
