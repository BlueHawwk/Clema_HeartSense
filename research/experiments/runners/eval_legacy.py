"""Evaluate legacy estimates -> results/baseline/legacy_metrics.csv"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(LAB))
from src.data.loader import load_all
from src.evaluation import metrics as M

segs = load_all(12)
est = pd.read_csv(LAB / "results/baseline/legacy_estimates.csv")
rows = []
for v, g in est.groupby("variant"):
    g = g.reset_index(drop=True)
    for mode, col in (("display", "hr_display"), ("trusted", "hr_trusted")):
        e = g.assign(hr=g[col])
        lag, curve = M.best_lag(e, segs, np.arange(-6, 13, 1.0))
        for L in sorted({0.0, lag}):
            df = M.attach_reference(e, segs, L)
            for by in (("activity",), ("rec_id",)):
                r = M.report(df, by).rename(columns={by[0]: "group"})
                r.insert(0, "lag_s", L); r.insert(0, "mode", mode); r.insert(0, "variant", v); r.insert(3, "group_by", by[0])
                rows.append(r)
out = pd.concat(rows, ignore_index=True)
out.to_csv(LAB / "results/baseline/legacy_metrics.csv", index=False)
pd.set_option("display.width", 250)
sel = out[(out.group_by == "activity")]
print(sel[["variant", "mode", "lag_s", "group", "n_seconds", "coverage", "mae", "within5", "within10", "octave", "bias"]].round(3).to_string())
print(out[(out.group_by == "rec_id") & (out.variant == "v3_default_c2") & (out["mode"] == "display") & (out.lag_s == 0)][["group", "n_seconds", "mae", "within5", "bias"]].round(2).to_string())
