"""E27: SQI-switching variants and hybrids with v5."""
import pickle, sys
from pathlib import Path
import numpy as np, pandas as pd
from joblib import Parallel, delayed
LAB = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(LAB))
from src.bench import core as C, algos2 as B, v5
import experiments.runners.verify_candidates as V
from src.evaluation import metrics as M
from experiments import sct_lab as X

VARS = {"B03_k1_z+mf": dict(k=1, pool="z+mf"), "B03a_k2": dict(k=2, pool="z+mf"), "B03b_k3": dict(k=3, pool="z+mf"),
        "B03c_k2_weighted": dict(k=2, pool="z+mf", weight=True), "B03d_k1_z_only": dict(k=1, pool="z"),
        "B03e_k1_with_fb": dict(k=1, pool="z+mf+fb"), "B03f_k2_with_fb": dict(k=2, pool="z+mf+fb"),
        "B03g_k1_incl_back": dict(k=1, pool="z4+mf")}

def run(path):
    c = pickle.load(open(path, "rb"))
    out = {}
    maps = {}
    for n, kw in VARS.items():
        F, has, motv = B.sqi_switch_k(c, **kw); maps[n] = (F, has, motv)
        hr, conf, D = C.tail(F, has, *motv)
        out[n] = C.frame(c, np.where(has, hr, np.nan), conf, D)
    F5, h5, m5 = v5.evidence(c)
    Fb, hb, mb = maps["B03_k1_z+mf"]
    for n, F in {"H1_avg_v5_B03": 0.5 * (F5 + Fb), "H2_v5rest_B03move": np.where((m5[0] > 0.3)[:, None], Fb, F5)}.items():
        hr, conf, D = C.tail(F, h5 | hb, *m5)
        out[n] = C.frame(c, np.where(h5 | hb, hr, np.nan), conf, D)
    return out

res = Parallel(n_jobs=7)(delayed(run)(p) for p in V.PATHS)
rows = []
for n in res[0]:
    df = pd.concat([r[n] for r in res], ignore_index=True); df.to_csv(LAB / f"results/tables/bench_{n}.csv", index=False)
    s = C.summary(df, n); rows.append(s)
    X.log(f"bench_{n}", "E27 SQI-switching variants/hybrids", {"algo": n}, M.report(df[df.rec_id.isin(C.DEV)], ("activity",)), dict(score2=s["score2"]))
rows.append(C.summary(pd.read_csv(LAB / "results/tables/verify_v5.csv"), "v5"))
T = pd.DataFrame(rows).sort_values("score2")
out = LAB / "results/tables/bench_summary.csv"
old = pd.read_csv(out); pd.concat([old[~old.algo.isin(T.algo)], T]).sort_values("score2").to_csv(out, index=False)
pd.set_option("display.width", 260); print(T.to_string(index=False))
