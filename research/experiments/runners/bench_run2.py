"""E26: challenge-winner-inspired methods B01-B06 vs v5 (same files, same tail where applicable)."""
import pickle, sys
from pathlib import Path
import numpy as np, pandas as pd
from joblib import Parallel, delayed
LAB = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(LAB))
from src.bench import core as C, algos2 as B, v5
import experiments.runners.verify_candidates as V
from src.evaluation import metrics as M
from experiments import sct_lab as X

def run(path):
    c = pickle.load(open(path, "rb"))
    out = {"B01_troika_tracker": B.run_troika(c), "B02_wfpv_wiener": B.run_map(c, B.wiener),
           "B03_sqi_switching": B.run_map(c, B.sqi_switch), "B04_clie_bayes": B.run_map(c, B.clie),
           "B05_specmar_subtraction": B.run_map(c, B.specsub)}
    base = v5.estimate(c)
    others = V.run(c, ["K3_v4_c1", "K5_A27_noback", "K6_A27_c1w"])
    out["B06_median_vote"] = B.run_vote(c, [base] + list(others.values()))
    return out

res = Parallel(n_jobs=7)(delayed(run)(p) for p in V.PATHS)
rows = []
for n in res[0]:
    df = pd.concat([r[n] for r in res], ignore_index=True); df.to_csv(LAB / f"results/tables/bench_{n}.csv", index=False)
    s = C.summary(df, n); rows.append(s)
    X.log(f"bench_{n}", "E26 challenge-winner-inspired methods", {"algo": n}, M.report(df[df.rec_id.isin(C.DEV)], ("activity",)), dict(score2=s["score2"]))
rows.append(C.summary(pd.read_csv(LAB / "results/tables/verify_v5.csv"), "v5 (best)"))
rows.append(C.summary(pd.read_csv(LAB / "results/tables/verify_K1_v4.csv"), "v4"))
T = pd.DataFrame(rows).sort_values("score2")
out = LAB / "results/tables/bench_summary.csv"
old = pd.read_csv(out); pd.concat([old[~old.algo.isin(T.algo)], T]).sort_values("score2").to_csv(out, index=False)
pd.set_option("display.width", 260); print(T.to_string(index=False))
