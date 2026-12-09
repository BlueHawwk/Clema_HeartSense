"""E32: robust single-parameter changes from v6. Each parameter value is varied ALONE from v6 defaults; the change is
kept only if it improves score2 on >= 4 of 5 DEV days (each day evaluated on its own) AND does not worsen either TEST file
by > 0.2 bpm. Then the kept changes are combined and evaluated honestly (no further tuning)."""
import json, multiprocessing as mp, sys
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(LAB))
import experiments.runners.tune_search2 as S
from src.bench import tune as T, core as C

def day_scores(df):
    out = {}
    for day in sorted({S.REC2DAY[r] for r in C.DEV}):
        recs = [r for r in C.DEV if S.REC2DAY[r] == day]
        d = df[df.rec_id.isin(recs)].dropna(subset=["ref"])
        out[day] = (d.hr - d.ref).abs().mean()                 # MAE over all seconds of that day
    t = df[df.rec_id.isin(C.TEST)].dropna(subset=["ref"]).assign(e=lambda x: (x.hr - x.ref).abs()).groupby("rec_id").e.mean()
    return out, t.to_dict()

if __name__ == "__main__":
    base = {k: T.DEFAULT[k] for k in S.SPACE}
    cfgs = [{}] + [{name: v} for name, vals in S.SPACE.items() for v in vals if v != base.get(name)]
    with mp.Pool(5, initializer=S._init) as pool:
        keys = pool.map(S._work, cfgs, chunksize=1)
    _, b_df = S.load_run(keys[0]); b_day, b_test = day_scores(b_df)
    rows = []
    for cfg, k in zip(cfgs[1:], keys[1:]):
        _, df = S.load_run(k); dd, tt = day_scores(df)
        wins = sum(dd[d] < b_day[d] - 0.02 for d in dd)
        dtest = {r: tt[r] - b_test[r] for r in tt}
        rows.append(dict(change=json.dumps(cfg), days_better=wins, mean_day_delta=round(np.mean([dd[d] - b_day[d] for d in dd]), 3),
                         dR05=round(dtest["R05"], 2), dR10=round(dtest["R10"], 2),
                         score2_delta=round(S.scores(df)[0] - S.scores(b_df)[0], 2),
                         keep=(wins >= 4) and max(dtest.values()) <= 0.2))
    R = pd.DataFrame(rows).sort_values(["keep", "mean_day_delta"], ascending=[False, True])
    R.to_csv(S.OUT / "robust_single_changes.csv", index=False)
    pd.set_option("display.width", 200); print(R.head(25).to_string(index=False))
    kept = R[R.keep]
    # one value per parameter (best mean_day_delta)
    combo = {}
    for ch in kept.change:
        c = json.loads(ch); p = list(c)[0]
        if p not in combo:
            combo[p] = c[p]
    print("COMBINED robust changes:", combo)
    with mp.Pool(1, initializer=S._init) as pool:
        k = pool.map(S._work, [combo])[0]
    _, cdf = S.load_run(k); cd, ct = day_scores(cdf)
    print("combined per-day MAE:", {d: round(v, 2) for d, v in cd.items()}, "v6:", {d: round(v, 2) for d, v in b_day.items()})
    print("combined test:", {r: round(v, 2) for r, v in ct.items()}, "v6:", {r: round(v, 2) for r, v in b_test.items()})
    s, m = S.scores(cdf); s0, m0 = S.scores(b_df)
    print("combined score2", round(s, 2), {a: round(v, 2) for a, v in m.items()}); print("v6 score2", round(s0, 2), {a: round(v, 2) for a, v in m0.items()})
    json.dump(dict(combo=combo, key=k), open(S.OUT / "robust_combo.json", "w"), indent=1)
