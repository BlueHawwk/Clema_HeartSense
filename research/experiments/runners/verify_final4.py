"""E28: final rigorous comparison: v4, v5, B03, H2, H3 - summary, per-file, block-bootstrap CI vs v5 and vs v4, cold start."""
import pickle, sys
from pathlib import Path
import numpy as np, pandas as pd
from joblib import Parallel, delayed
LAB = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(LAB))
from src.bench import core as C, v6
import experiments.runners.verify_candidates as V
from src.evaluation import metrics as M
from experiments import sct_lab as X

def run(path):
    c = pickle.load(open(path, "rb"))
    return {"H2": v6.estimate(c, "H2"), "H3": v6.estimate(c, "H3")}
res = Parallel(n_jobs=7)(delayed(run)(p) for p in V.PATHS)
D = {n: pd.concat([r[n] for r in res], ignore_index=True) for n in ("H2", "H3")}
for n, d in D.items():
    d.to_csv(LAB / f"results/tables/verify_{n}.csv", index=False)
    X.log(f"v6_{n}", "E28 SQI-switching hybrids", {"variant": n}, M.report(d[d.rec_id.isin(C.DEV)], ("activity",)), dict(score2=C.summary(d, n)["score2"]))
D["v4"] = pd.read_csv(LAB / "results/tables/verify_K1_v4.csv"); D["v5"] = pd.read_csv(LAB / "results/tables/verify_v5.csv")
D["B03"] = pd.read_csv(LAB / "results/tables/bench_B03_k1_z+mf.csv")
pd.set_option("display.width", 260)
print(pd.DataFrame([C.summary(d, n) for n, d in D.items()]).sort_values("score2").to_string(index=False))
pf = pd.DataFrame({n: d.dropna(subset=["ref"]).assign(e=lambda x: (x.hr - x.ref).abs()).groupby("rec_id").e.mean().round(2) for n, d in D.items()})
print(pf.to_string())
def boot(base, cand):
    b = base.dropna(subset=["ref"]).copy(); b["blk"] = b.seg_id + "_" + (b.t // 60).astype(int).astype(str)
    m = b.merge(cand[["seg_id", "t", "hr"]], on=["seg_id", "t"], suffixes=("_b", "_c"))
    m["diff"] = (m.hr_c - m.ref).abs() - (m.hr_b - m.ref).abs()
    rng = np.random.default_rng(2); out = {}
    for act, g in list(m.groupby("activity")) + [("ALL", m)]:
        bl = g.groupby("blk")["diff"].agg(["sum", "size"]).to_numpy()
        bs = [bl[i, 0].sum() / bl[i, 1].sum() for i in (rng.integers(0, len(bl), len(bl)) for _ in range(3000))]
        out[act] = f"{g['diff'].mean():+.2f} [{np.percentile(bs, 2.5):+.2f};{np.percentile(bs, 97.5):+.2f}]"
    return out
print("\nvs v5:"); print(pd.DataFrame({n: boot(D["v5"], D[n]) for n in ("B03", "H2", "H3")}).to_string())
print("\nvs v4:"); print(pd.DataFrame({n: boot(D["v4"], D[n]) for n in ("v5", "B03", "H2", "H3")}).to_string())
for n in ("v4", "v5", "B03", "H2", "H3"):
    d = D[n].dropna(subset=["ref"]).assign(e=lambda x: (x.hr - x.ref).abs(), rel=lambda x: (x.D.fillna(0) <= 0.6) & (x.conf >= 0.3))
    print(n, "wrong&reliable %", round(100 * ((d.e > 10) & d.rel).mean(), 2), "| reliable MAE", round(d.e[d.rel].mean(), 2), "cov", round(d.rel.mean(), 3))
def cold(path, variant):
    c = pickle.load(open(path, "rb")); out = []
    for a in range(0, max(1, len(c["t"]) - 150 * 50), 45 * 50):
        cs = V.slice_cache(c, a, a + 150 * 50)
        if len(cs["t"]) < 150 * 50: continue
        df = v6.estimate(cs, variant); df["since"] = df.t - cs["t"][0]; df["start"] = a; out.append(df)
    return out
for variant in ("H2", "H3"):
    cs = pd.concat([d for r in Parallel(n_jobs=7)(delayed(cold)(p, variant) for p in V.PATHS) for d in r]).dropna(subset=["ref"])
    cs["e"] = (cs.hr - cs.ref).abs()
    late = cs[cs.since > 90].groupby(["activity", "seg_id", "start"]).e.mean()
    print(variant, "cold start stuck:", (late > 10).groupby("activity").mean().round(2).to_dict())
