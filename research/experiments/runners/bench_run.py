"""Run benchmark algorithms (DSP set) over all segments, same v4 tail, summary table + registry log."""
import glob, pickle, sys, time
from pathlib import Path
import numpy as np, pandas as pd
from joblib import Parallel, delayed
LAB = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(LAB))
from src.bench import core as C, algos as A
from experiments import sct_lab as X

PATHS = sorted(glob.glob(str(LAB / "data/processed/bench/*.pkl")))

def run_seg(path, names):
    c = pickle.load(open(path, "rb"))
    ctx = {"mot": C.motion_feats(c)}
    out = {}
    for n in names:
        t0 = time.perf_counter()
        F, has = A.DSP[n](c, ctx)
        hr, conf, D = C.tail(F, has, *ctx["mot"])
        out[n] = (C.frame(c, np.where(has, hr, np.nan), conf, D), time.perf_counter() - t0)
    return out

if __name__ == "__main__":
    names = sys.argv[1:] or list(A.DSP)
    res = Parallel(n_jobs=7)(delayed(run_seg)(p, names) for p in PATHS)
    rows = []
    for n in names:
        df = pd.concat([r[n][0] for r in res], ignore_index=True)
        row = C.summary(df, n); row["cpu_s"] = round(sum(r[n][1] for r in res), 1); rows.append(row)
        df.to_csv(LAB / f"results/tables/bench_{n}.csv", index=False)
        from src.evaluation import metrics as M
        X.log(f"bench_{n}", "E20 iteration-4 benchmark (same v4 tail)", {"algo": n},
              M.report(df[df.rec_id.isin(C.DEV)], ("activity",)), dict(score2=row["score2"]))
    T = pd.DataFrame(rows).sort_values("score2")
    out = LAB / "results/tables/bench_summary.csv"
    if out.exists():
        old = pd.read_csv(out); T = pd.concat([old[~old.algo.isin(T.algo)], T]).sort_values("score2")
    T.to_csv(out, index=False)
    pd.set_option("display.width", 250); print(T.to_string(index=False))
