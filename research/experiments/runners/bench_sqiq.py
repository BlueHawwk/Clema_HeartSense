import pickle, sys
from pathlib import Path
import numpy as np, pandas as pd
from joblib import Parallel, delayed
LAB = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(LAB))
from src.bench import core as C, algos2 as B
import experiments.runners.verify_candidates as V
from src.evaluation import metrics as M
from experiments import sct_lab as X
def run(p):
    c = pickle.load(open(p, "rb")); out = {}
    for n, q in (("B07_v6_prominence", "prominence"), ("B08_v6_agreement", "agree")):
        F, has, motv = B.v6_q(c, q); hr, conf, D = C.tail(F, has, *motv); out[n] = C.frame(c, np.where(has, hr, np.nan), conf, D)
    return out
res = Parallel(n_jobs=4)(delayed(run)(p) for p in V.PATHS)
rows = []
for n in res[0]:
    df = pd.concat([r[n] for r in res], ignore_index=True); df.to_csv(LAB / f"results/tables/bench_{n}.csv", index=False)
    s = C.summary(df, n); rows.append(s)
    X.log(f"bench_{n}", "E29 SQI quality measures", {"algo": n}, M.report(df[df.rec_id.isin(C.DEV)], ("activity",)), dict(score2=s["score2"]))
rows.append(C.summary(pd.read_csv(LAB / "results/tables/verify_H3.csv"), "v6_H3 (peak)"))
out = LAB / "results/tables/bench_summary.csv"; T = pd.DataFrame(rows)
old = pd.read_csv(out); pd.concat([old[~old.algo.isin(T.algo)], T]).sort_values("score2").to_csv(out, index=False)
pd.set_option("display.width", 260); print(T.sort_values("score2").to_string(index=False))
