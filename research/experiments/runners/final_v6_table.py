"""Fresh re-run of v6 (default parameters) on all 10 files: per-file and per-activity table + reliable mode."""
import glob, pickle, sys
from pathlib import Path
import numpy as np, pandas as pd
from joblib import Parallel, delayed
LAB = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(LAB))
from src.bench import v6
df = pd.concat(Parallel(n_jobs=5)(delayed(lambda p: v6.estimate(pickle.load(open(p, "rb")), "H3"))(p)
                                  for p in sorted(glob.glob(str(LAB / "data/processed/bench/*.pkl")))), ignore_index=True)
df.to_csv(LAB / "results/tables/final_v6_rerun.csv", index=False)
d = df.dropna(subset=["ref"]).copy(); d["e"] = (d.hr - d.ref).abs(); d["rel"] = (d.D.fillna(0) <= 0.6) & (d.conf >= 0.35)
NAME = {"R01": "walking_realtime", "R02": "moving_higher_bpm", "R03": "walking+marching", "R04": "marching_low", "R05": "barkin_high_bpm (TEST)",
        "R06": "fast_walking_high_bpm", "R07": "sitting", "R08": "standing", "R09": "walking_diff_her_stab.", "R10": "walkingBetterStabl (TEST)"}
def row(g, label, extra):
    r = g[g.rel]
    return dict(**extra, s=len(g), MAE=round(g.e.mean(), 2), w5=f"{(g.e <= 5).mean():.0%}", w10=f"{(g.e <= 10).mean():.0%}",
                r=round(np.corrcoef(g.hr.fillna(g.hr.mean()), g.ref)[0, 1], 2) if g.ref.std() > 0 else np.nan,
                rel=f"{r.e.mean():.1f} @ {g.rel.mean():.0%}" if len(r) else "—",
                grade="good" if g.e.mean() <= 3.5 else ("fair" if g.e.mean() <= 8 else "POOR"))
rows = [row(g, r, dict(file=r, name=NAME[r], activity=g.activity.mode()[0], HR=f"{g.ref.min():.0f}-{g.ref.max():.0f}")) for r, g in d.groupby("rec_id")]
pd.set_option("display.width", 250); print(pd.DataFrame(rows).to_string(index=False)); print()
rows = [row(g, a, dict(activity=a)) for a, g in d.groupby("activity")] + [row(d, "ALL", dict(activity="ALL"))]
print(pd.DataFrame(rows).to_string(index=False))
