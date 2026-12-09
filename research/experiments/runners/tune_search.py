"""E31: parameter optimisation of the v6 family (no NN).
Stage A: sanity (DEFAULT == v6). Stage B: random search. Stage C: coordinate descent from the best.
Objective: score2 on DEV (8 recordings). Honest estimate: nested leave-one-DAY-out selection over ALL evaluated
configs (config chosen on the other days, scored on the held-out day). Everything stored for later analysis."""
import json, pickle, sys, time
from pathlib import Path
import numpy as np, pandas as pd
from joblib import Parallel, delayed
LAB = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(LAB))
from src.bench import tune as T, core as C

SPACE = dict(win_rest=[400, 500, 600], win_move=[400, 500, 600], pool_rest=["z+mf+fb", "fb+mf", "z+mf", "fb"],
             pool_move=["z+mf", "z", "z20+mf", "c1+mf", "z+mf+fb"], k_rest=[1, 2], k_move=[1, 2], w2=[0.3, 0.5, 0.7],
             wh=[0.0, 0.3, 0.5], q_smooth=[0, 3, 5], g_rm=[0.2, 0.3, 0.5], beta_q=[0.0, 1.0, 2.0], cad_pen=[0.5, 0.7, 1.0],
             cad_tol=[0.08, 0.1, 0.13], beta=[0.7, 1.0, 1.5, 2.0], sr=[1.0, 1.5, 2.0], sm=[2.0, 3.0, 4.5],
             mix=[0.005, 0.01, 0.03], psd=[15.0, 25.0, 40.0], dpr=[0.6, 0.7, 0.8], phr=[100.0, 110.0, 120.0], use_prior=[0, 1])
DATA = None


def init():
    global DATA
    if DATA is None:
        DATA = T.load_all()


def eval_cfg(p):
    init()
    return [T.run(P, {**T.DEFAULT, **p}) for P in DATA]


def frame(res):
    return pd.concat([pd.DataFrame(r) for r in res], ignore_index=True)


def scores(df, recs=C.DEV):
    d = df[df.rec_id.isin(recs)].dropna(subset=["ref"])
    e = (d.hr - d.ref).abs()
    mae = e.groupby(d.activity).mean()
    v = [mae.get(a, np.nan) for a in C.ACTS]
    s2 = float(0.5 * np.nanmean(v) + 0.5 * np.nanmax(v)) if np.isfinite(v).any() else np.nan
    return s2, mae.to_dict()


def batch(cfgs, n_jobs=7):
    return Parallel(n_jobs=n_jobs, batch_size=1)(delayed(eval_cfg)(p) for p in cfgs)


if __name__ == "__main__":
    out = LAB / "results/tables/tune"; out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    allres = []                                       # (cfg, df)
    t0 = time.time()
    # A: sanity
    base = {}
    df = frame(eval_cfg(base)); allres.append((base, df))
    print("DEFAULT (v6):", round(scores(df)[0], 2), flush=True)
    # B: random search
    cfgs = [{k: v[rng.integers(len(v))] for k, v in SPACE.items()} for _ in range(int(sys.argv[1]) if len(sys.argv) > 1 else 210)]
    for cfg, res in zip(cfgs, batch(cfgs)):
        allres.append((cfg, frame(res)))
    print("random done", len(cfgs), round(time.time() - t0), "s", flush=True)
    # C: coordinate descent (2 passes) from best so far
    def best_cfg():
        sc = [scores(d)[0] for _, d in allres]
        return allres[int(np.nanargmin(sc))][0], np.nanmin(sc)
    cur, cur_s = best_cfg()
    cur = {**{k: T.DEFAULT.get(k) for k in SPACE}, **cur}
    for ps in range(2):
        for k, vals in SPACE.items():
            cand = [{**cur, k: v} for v in vals if v != cur.get(k)]
            res = batch(cand)
            for cfg, r in zip(cand, res):
                d = frame(r); allres.append((cfg, d))
                s = scores(d)[0]
                if s < cur_s - 1e-6:
                    cur, cur_s = cfg, s
        print(f"pass {ps + 1}: best score2 {cur_s:.2f}", round(time.time() - t0), "s", flush=True)
    # save all
    rows = []
    for i, (cfg, d) in enumerate(allres):
        s2, mae = scores(d)
        t = d[d.rec_id.isin(C.TEST)].dropna(subset=["ref"]).assign(e=lambda x: (x.hr - x.ref).abs()).groupby("rec_id").e.mean()
        rows.append(dict(i=i, score2=s2, **{f"mae_{a}": mae.get(a, np.nan) for a in C.ACTS + ("stand_sit",)},
                         R05=t.get("R05", np.nan), R10=t.get("R10", np.nan), cfg=json.dumps(cfg, default=float)))
    R = pd.DataFrame(rows); R.to_csv(out / "search_results.csv", index=False)
    pickle.dump(allres, open(LAB / "data/processed/tune_allres.pkl", "wb"))
    # nested leave-one-day-out over all evaluated configs
    days = sorted({C.DAY[s] for s in allres[0][1][allres[0][1].rec_id.isin(C.DEV)].session.unique()})
    held = []
    for dday in days:
        tr_recs = [r for r in C.DEV if C.DAY[{"R01": "S01", "R02": "S02", "R03": "S03", "R04": "S04", "R06": "S06", "R07": "S07", "R08": "S07", "R09": "S07"}[r]] != dday]
        te_recs = [r for r in C.DEV if r not in tr_recs]
        sc = [scores(d, tr_recs)[0] for _, d in allres]
        b = int(np.nanargmin(sc))
        held.append(allres[b][1][allres[b][1].rec_id.isin(te_recs)])
        print("day", dday, "-> cfg", b, flush=True)
    H = pd.concat(held)
    print("NESTED LODO estimate of the tuned procedure:", round(scores(H)[0], 2), {k: round(v, 2) for k, v in scores(H)[1].items()})
    print("v6 default:", round(scores(allres[0][1])[0], 2), {k: round(v, 2) for k, v in scores(allres[0][1])[1].items()})
    best, bs = best_cfg()
    print("BEST (full DEV):", round(bs, 2), json.dumps(best, default=float))
    print(R.sort_values("score2").head(10).drop(columns="cfg").round(2).to_string(index=False))
