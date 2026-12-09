"""E25: v5 (K7 + chest-1 fallback) vs v4: summary, per-file, bootstrap CI, cold start."""
import pickle, sys
from pathlib import Path
import numpy as np, pandas as pd
from joblib import Parallel, delayed
LAB = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(LAB))
from src.bench import core as C, v5
import experiments.runners.verify_candidates as V
from src.evaluation import metrics as M
from experiments import sct_lab as X

full = Parallel(n_jobs=7)(delayed(lambda p: v5.estimate(pickle.load(open(p, "rb"))))(p) for p in V.PATHS)
d5 = pd.concat(full, ignore_index=True); d5.to_csv(LAB / "results/tables/verify_v5.csv", index=False)
d4 = pd.read_csv(LAB / "results/tables/verify_K1_v4.csv")
pd.set_option("display.width", 260)
print(pd.DataFrame([C.summary(d4, "v4"), C.summary(d5, "v5")]).to_string(index=False))
X.log("v5_candidate", "E25 v5 = motion-gated A27(no back) / v4-chest1", {"gate": v5.GATE}, M.report(d5[d5.rec_id.isin(C.DEV)], ("activity",)),
      dict(score2=C.summary(d5, "v5")["score2"]), split="ALL")
b = d4.dropna(subset=["ref"]); b["blk"] = b.seg_id + "_" + (b.t // 60).astype(int).astype(str)
m = b.merge(d5[["seg_id", "t", "hr", "conf", "D"]], on=["seg_id", "t"], suffixes=("_b", "_c"))
m["diff"] = (m.hr_c - m.ref).abs() - (m.hr_b - m.ref).abs()
rng = np.random.default_rng(1); rows = []
for act, g in list(m.groupby("activity")) + [("ALL", m)]:
    bl = g.groupby("blk")["diff"].agg(["sum", "size"]).to_numpy()
    bs = [bl[idx, 0].sum() / bl[idx, 1].sum() for idx in (rng.integers(0, len(bl), len(bl)) for _ in range(3000))]
    rows.append(dict(activity=act, mean_diff=round(g["diff"].mean(), 2), ci=f"{np.percentile(bs, 2.5):.2f}..{np.percentile(bs, 97.5):.2f}"))
print(pd.DataFrame(rows).to_string(index=False))
# per-file reliable
for name, d in (("v4", d4), ("v5", d5)):
    d = d.dropna(subset=["ref"]).assign(e=lambda x: (x.hr - x.ref).abs(), rel=lambda x: (x.D.fillna(0) <= 0.6) & (x.conf >= 0.3))
    print(name, "reliable per file:", d.groupby("rec_id").apply(lambda g: f"{g.e[g.rel].mean():.1f}@{g.rel.mean():.0%}").to_dict(),
          "| wrong&reliable %:", round(100 * ((d.e > 10) & d.rel).mean(), 2))
# cold start
def cold(path):
    c = pickle.load(open(path, "rb")); out = []
    for a in range(0, max(1, len(c["t"]) - 150 * 50), 45 * 50):
        cs = V.slice_cache(c, a, a + 150 * 50)
        if len(cs["t"]) < 150 * 50: continue
        df = v5.estimate(cs); df["since"] = df.t - cs["t"][0]; df["start"] = a; out.append(df)
    return out
cs = pd.concat([d for r in Parallel(n_jobs=7)(delayed(cold)(p) for p in V.PATHS) for d in r]).dropna(subset=["ref"])
cs["e"] = (cs.hr - cs.ref).abs()
late = cs[cs.since > 90].groupby(["activity", "seg_id", "start"]).e.mean()
print("v5 cold start stuck share:", (late > 10).groupby("activity").mean().round(2).to_dict())
print("v4 cold start stuck share:", pd.read_csv(LAB / "results/tables/verify_coldstart_stuck.csv", index_col=0).loc["K1_v4"].to_dict())
