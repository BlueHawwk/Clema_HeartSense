"""E24: hybrids of the two finalist families: K5 (A27 no back) + K3 (v4 chest-1).
  K7_gate{g}: K5 evidence when motion <= g, K3 evidence when motion > g
  K8_avg    : 0.5 K5 + 0.5 K3 always
  K9_avg_c1w: 0.5 K6 + 0.5 K3"""
import pickle, sys
from pathlib import Path
import numpy as np, pandas as pd
from joblib import Parallel, delayed
LAB = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(LAB))
from src.bench import core as C
import experiments.runners.verify_candidates as V

def run(path):
    c = pickle.load(open(path, "rb"))
    ctx = {}
    cm = dict(c); cm["low"] = c["low"][:, list(V.MOT)]
    ctx["mot"] = C.motion_feats(cm)
    F5, h5 = V.cand("K5_A27_noback", c, ctx); F3, h3 = V.cand("K3_v4_c1", c, ctx); F6, h6 = V.cand("K6_A27_c1w", c, ctx)
    mot = ctx["mot"][0]
    out = {}
    variants = {f"K7_gate{g}": (np.where((mot > g)[:, None], F3, F5), h5 | h3) for g in (0.7, 0.9, 1.2)}
    variants.update({"K8_avg": (0.5 * (F5 + F3), h5 | h3), "K9_avg_c1w": (0.5 * (F6 + F3), h6 | h3)})
    for n, (F, has) in variants.items():
        hr, conf, D = C.tail(F, has, *ctx["mot"])
        out[n] = C.frame(c, np.where(has, hr, np.nan), conf, D)
    return out

res = Parallel(n_jobs=7)(delayed(run)(p) for p in V.PATHS)
names = list(res[0])
dfs = {n: pd.concat([r[n] for r in res], ignore_index=True) for n in names}
for n, d in dfs.items():
    d.to_csv(LAB / f"results/tables/verify_{n}.csv", index=False)
rows = [C.summary(d, n) for n, d in dfs.items()]
for n in ("K1_v4", "K3_v4_c1", "K5_A27_noback"):
    rows.append(C.summary(pd.read_csv(LAB / f"results/tables/verify_{n}.csv"), n))
pd.set_option("display.width", 260); print(pd.DataFrame(rows).sort_values("score2").to_string(index=False))
pf = pd.DataFrame({n: d.dropna(subset=["ref"]).assign(e=lambda x: (x.hr - x.ref).abs()).groupby("rec_id").e.mean().round(2) for n, d in dfs.items()})
print(pf.to_string())
