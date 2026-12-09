"""E31 (robust rewrite): parameter optimisation of the v6 family (no NN).
- persistent multiprocessing.Pool (data loaded ONCE per worker), 5 workers
- every config saved immediately: results/tables/tune/runs/<hash>.pkl (+ progress log) -> resumable
Stages: sanity, random search, 2 coordinate-descent passes, nested leave-one-day-out estimate.
Usage: py -I experiments/runners/tune_search2.py [n_random]"""
import hashlib, json, multiprocessing as mp, pickle, sys, time
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(LAB))
from src.bench import tune as T, core as C

OUT = LAB / "results/tables/tune"; RUNS = OUT / "runs"
SPACE = dict(win_rest=[400, 500, 600], win_move=[400, 500, 600], pool_rest=["z+mf+fb", "fb+mf", "z+mf", "fb"],
             pool_move=["z+mf", "z", "z20+mf", "c1+mf", "z+mf+fb"], k_rest=[1, 2], k_move=[1, 2], w2=[0.3, 0.5, 0.7],
             wh=[0.0, 0.3, 0.5], q_smooth=[0, 3, 5], g_rm=[0.2, 0.3, 0.5], beta_q=[0.0, 1.0, 2.0], cad_pen=[0.5, 0.7, 1.0],
             cad_tol=[0.08, 0.1, 0.13], beta=[0.7, 1.0, 1.5, 2.0], sr=[1.0, 1.5, 2.0], sm=[2.0, 3.0, 4.5],
             mix=[0.005, 0.01, 0.03], psd=[15.0, 25.0, 40.0], dpr=[0.6, 0.7, 0.8], phr=[100.0, 110.0, 120.0], use_prior=[0, 1])
REC2DAY = {"R01": 1, "R02": 2, "R03": 3, "R04": 4, "R05": 5, "R06": 6, "R07": 6, "R08": 6, "R09": 6, "R10": 6}
_DATA = None


def _init():
    global _DATA
    _DATA = T.load_all()


def key(cfg):
    return hashlib.md5(json.dumps(cfg, sort_keys=True, default=float).encode()).hexdigest()[:12]


def _work(cfg):
    k = key(cfg)
    f = RUNS / f"{k}.pkl"
    if f.exists():
        return k
    res = [T.run(P, {**T.DEFAULT, **cfg}) for P in _DATA]
    keep = [{kk: r[kk] for kk in ("seg_id", "rec_id", "session", "t", "ref", "activity", "hr", "conf", "D")} for r in res]
    pickle.dump(dict(cfg=cfg, res=keep), open(f, "wb"))
    return k


def load_run(k):
    d = pickle.load(open(RUNS / f"{k}.pkl", "rb"))
    return d["cfg"], pd.concat([pd.DataFrame(r) for r in d["res"]], ignore_index=True)


def scores(df, recs=C.DEV):
    d = df[df.rec_id.isin(recs)].dropna(subset=["ref"])
    mae = (d.hr - d.ref).abs().groupby(d.activity).mean()
    v = [mae.get(a, np.nan) for a in C.ACTS]
    return (float(0.5 * np.nanmean(v) + 0.5 * np.nanmax(v)) if np.isfinite(v).any() else np.nan), mae.to_dict()


def log(msg):
    print(msg, flush=True)
    with open(OUT / "progress.log", "a", encoding="utf-8") as fh:
        fh.write(time.strftime("%H:%M:%S ") + msg + "\n")


if __name__ == "__main__":
    RUNS.mkdir(parents=True, exist_ok=True)
    n_random = int(sys.argv[1]) if len(sys.argv) > 1 else 210
    rng = np.random.default_rng(42)
    t0 = time.time()
    with mp.Pool(5, initializer=_init) as pool:
        cache = {}

        def evaluate(cfgs):
            ks = pool.map(_work, cfgs, chunksize=1)
            out = []
            for cfg, k in zip(cfgs, ks):
                if k not in cache:
                    cache[k] = scores(load_run(k)[1])[0]
                out.append((cfg, k, cache[k]))
            return out

        base = evaluate([{}])[0]
        log(f"DEFAULT (v6) score2 {base[2]:.2f}")
        rnd = [{k: v[rng.integers(len(v))] for k, v in SPACE.items()} for _ in range(n_random)]
        for i in range(0, len(rnd), 30):
            evaluate(rnd[i:i + 30]); log(f"random {min(i + 30, len(rnd))}/{len(rnd)} done, {time.time() - t0:.0f} s, best so far {min(cache.values()):.2f}")
        allk = {k: s for k, s in cache.items()}
        best_k = min(allk, key=allk.get)
        cur = {**{k: T.DEFAULT.get(k) for k in SPACE}, **load_run(best_k)[0]}
        cur_s = allk[best_k]
        for ps in range(2):
            for name, vals in SPACE.items():
                cand = [{**cur, name: v} for v in vals if v != cur.get(name)]
                for cfg, k, s in evaluate(cand):
                    if s < cur_s - 1e-6:
                        cur, cur_s = cfg, s
                log(f"pass {ps + 1} param {name}: best {cur_s:.2f}")
        log(f"coordinate descent done, best {cur_s:.2f}, {time.time() - t0:.0f} s")
    # ---- analysis over ALL evaluated configs
    keys = [p.stem for p in RUNS.glob("*.pkl")]
    rows, frames = [], {}
    for k in keys:
        cfg, df = load_run(k); frames[k] = df
        s2, mae = scores(df)
        t = df[df.rec_id.isin(C.TEST)].dropna(subset=["ref"]).assign(e=lambda x: (x.hr - x.ref).abs()).groupby("rec_id").e.mean()
        rows.append(dict(key=k, score2=s2, **{f"mae_{a}": mae.get(a, np.nan) for a in C.ACTS + ("stand_sit",)},
                         R05=t.get("R05", np.nan), R10=t.get("R10", np.nan), cfg=json.dumps(cfg, default=float)))
    R = pd.DataFrame(rows).sort_values("score2"); R.to_csv(OUT / "search_results.csv", index=False)
    held = []
    for day in sorted({REC2DAY[r] for r in C.DEV}):
        tr = [r for r in C.DEV if REC2DAY[r] != day]; te = [r for r in C.DEV if REC2DAY[r] == day]
        b = min(frames, key=lambda k: scores(frames[k], tr)[0])
        held.append(frames[b][frames[b].rec_id.isin(te)]); log(f"nested LODO: day {day} -> {b}")
    H = pd.concat(held)
    s_n, m_n = scores(H)
    log(f"NESTED LODO estimate of tuned procedure: {s_n:.2f} " + json.dumps({k: round(v, 2) for k, v in m_n.items()}))
    log(f"BEST full-DEV: {R.iloc[0].score2:.2f} {R.iloc[0].cfg}")
    print(R.head(10).drop(columns="cfg").round(2).to_string(index=False))
