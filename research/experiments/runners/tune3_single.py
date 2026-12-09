"""E44b: robustness check - every single-parameter change from v6 default, scored per new file, on old DEV and TEST."""
import json, multiprocessing as mp, sys
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(LAB))
import experiments.runners.tune_search3 as S
from src.bench import tune as T
if __name__ == "__main__":
    cfgs = [{}] + [{k: v} for k, vals in S.SPACE.items() for v in vals if v != T.DEFAULT.get(k)]
    with mp.Pool(6, initializer=S._init) as pool:
        ks = pool.map(S._work, cfgs, chunksize=1)
    d0 = S.load_run(ks[0])[1]; base = d0.groupby("rec_id").e.mean()
    rows = []
    for cfg, k in zip(cfgs[1:], ks[1:]):
        df = S.load_run(k)[1]; m = df.groupby("rec_id").e.mean(); dd = (m - base)[S.NEW]
        rows.append(dict(change=json.dumps(cfg), new=round(S.s_new(df, S.NEW) - S.s_new(d0, S.NEW), 3), better=int((dd < -0.05).sum()),
                         worse=int((dd > 0.05).sum()), worst_file=round(dd.max(), 2), old_score2=round(S.s_old(df) - S.s_old(d0), 2),
                         R05=round(m["R05"] - base["R05"], 2), R10=round(m["R10"] - base["R10"], 2)))
    R = pd.DataFrame(rows).sort_values("new"); R.to_csv(S.OUT / "single_changes.csv", index=False)
    print(R.head(20).to_string(index=False))
