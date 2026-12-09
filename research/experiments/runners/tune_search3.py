"""E44: re-tune the v6 family with the new-hardware recordings R11-R16 (no NN).
Objective (selection): mean per-activity MAE on the NEW files used for selection, subject to no regression on old DEV
(score2_old <= default + 0.3; otherwise penalised). Honest estimate: nested leave-one-NEW-file-out - for each new file the
config is chosen on the other 5 new files (+ old-DEV guard) and scored on the held-out file; compared with default v6
on the same windows. TEST R05/R10 are not used for selection.
Usage: py -I experiments/runners/tune_search3.py [n_random]"""
import hashlib, json, multiprocessing as mp, pickle, sys, time
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(LAB))
from src.bench import tune as T, core as C
from experiments.runners.tune_search2 import SPACE

OUT = LAB / "results/tables/tune3"; RUNS = OUT / "runs"
NEW = [f"R{i}" for i in range(11, 17)]
OLD = C.DEV
SPACE = {**SPACE, "rel_c": [0.35]}            # unchanged reliability rule
_DATA = None


def _init():
    global _DATA
    _DATA = T.load_all()


def key(cfg):
    return hashlib.md5(json.dumps(cfg, sort_keys=True, default=float).encode()).hexdigest()[:12]


def _work(cfg):
    k = key(cfg); f = RUNS / f"{k}.pkl"
    if not f.exists():
        res = [T.run(P, {**T.DEFAULT, **cfg}) for P in _DATA]
        keep = [{kk: r[kk] for kk in ("seg_id", "rec_id", "t", "ref", "activity", "hr", "conf", "D")} for r in res]
        pickle.dump(dict(cfg=cfg, res=keep), open(f, "wb"))
    return k


def load_run(k):
    d = pickle.load(open(RUNS / f"{k}.pkl", "rb"))
    return d["cfg"], pd.concat([pd.DataFrame(r) for r in d["res"]], ignore_index=True).dropna(subset=["ref"]).assign(
        e=lambda x: (x.hr - x.ref).abs())


def s_new(df, recs):
    m = df[df.rec_id.isin(recs)].groupby("activity").e.mean()
    return float(m.mean())


def s_old(df):
    m = df[df.rec_id.isin(OLD)].groupby("activity").e.mean()
    v = [m.get(a, np.nan) for a in C.ACTS]
    return float(0.5 * np.nanmean(v) + 0.5 * np.nanmax(v))


def objective(df, recs, old_ref):
    return s_new(df, recs) + 2.0 * max(0.0, s_old(df) - old_ref - 0.3)


def log(msg):
    print(msg, flush=True)
    with open(OUT / "progress.log", "a", encoding="utf-8") as fh:
        fh.write(time.strftime("%H:%M:%S ") + msg + "\n")


if __name__ == "__main__":
    RUNS.mkdir(parents=True, exist_ok=True)
    n_random = int(sys.argv[1]) if len(sys.argv) > 1 else 300
    rng = np.random.default_rng(7); t0 = time.time()
    frames = {}
    with mp.Pool(6, initializer=_init) as pool:
        def evaluate(cfgs):
            ks = pool.map(_work, cfgs, chunksize=1)
            for k in ks:
                if k not in frames:
                    frames[k] = load_run(k)
            return ks
        kd = evaluate([{}])[0]; d0 = frames[kd][1]; OLD_REF = s_old(d0)
        log(f"DEFAULT v6: new {s_new(d0, NEW):.3f}  old score2 {OLD_REF:.2f}")
        obj = lambda k: objective(frames[k][1], NEW, OLD_REF)
        rnd = [{k: v[rng.integers(len(v))] for k, v in SPACE.items()} for _ in range(n_random)]
        for i in range(0, len(rnd), 60):
            evaluate(rnd[i:i + 60]); log(f"random {min(i + 60, len(rnd))}/{len(rnd)} {time.time() - t0:.0f} s best {min(map(obj, frames)):.3f}")
        # coordinate descent from default and from best random
        for start in (kd, min(frames, key=obj)):
            cur = {**{k: T.DEFAULT.get(k) for k in SPACE}, **frames[start][0]}; cur_s = obj(start)
            for ps in range(2):
                for name, vals in SPACE.items():
                    cand = [{**cur, name: v} for v in vals if v != cur.get(name)]
                    for cfg, k in zip(cand, evaluate(cand)):
                        if obj(k) < cur_s - 1e-6:
                            cur, cur_s = cfg, obj(k)
                log(f"descent from {start} pass {ps + 1}: {cur_s:.3f}  {time.time() - t0:.0f} s")
    rows = []
    for k, (cfg, df) in frames.items():
        e = df[df.rec_id.isin(NEW)]
        rows.append(dict(key=k, obj=obj(k), new=s_new(df, NEW), old_score2=s_old(df),
                         **{f"new_{a}": v for a, v in e.groupby("activity").e.mean().items()},
                         **{f"{r}": v for r, v in e.groupby("rec_id").e.mean().items()},
                         R05=df[df.rec_id == "R05"].e.mean(), R10=df[df.rec_id == "R10"].e.mean(), cfg=json.dumps(cfg, default=float)))
    R = pd.DataFrame(rows).sort_values("obj"); R.to_csv(OUT / "search_results.csv", index=False)
    # nested leave-one-new-file-out
    held, base = [], []
    for r in NEW:
        tr = [x for x in NEW if x != r]
        b = min(frames, key=lambda k: objective(frames[k][1], tr, OLD_REF))
        held.append(frames[b][1][frames[b][1].rec_id == r]); base.append(d0[d0.rec_id == r])
        log(f"nested: hold {r} -> {b} held MAE {held[-1].e.mean():.2f} vs default {base[-1].e.mean():.2f}")
    H, B0 = pd.concat(held), pd.concat(base)
    log(f"NESTED estimate (new files): tuned {H.e.mean():.3f} / per-act {s_new(H, NEW):.3f}  vs default {B0.e.mean():.3f} / {s_new(B0, NEW):.3f}")
    m = B0[["seg_id", "t", "e"]].merge(H[["seg_id", "t", "e"]], on=["seg_id", "t"], suffixes=("_d", "_h"))
    m["blk"] = m.seg_id + (m.t // 60).astype(int).astype(str); m["diff"] = m.e_h - m.e_d
    bl = m.groupby("blk")["diff"].agg(["sum", "size"]).to_numpy(); g = np.random.default_rng(3)
    bs = [bl[i, 0].sum() / bl[i, 1].sum() for i in (g.integers(0, len(bl), len(bl)) for _ in range(3000))]
    log(f"tuned - default: {m['diff'].mean():+.3f} [{np.percentile(bs, 2.5):+.3f}; {np.percentile(bs, 97.5):+.3f}]")
    log(f"BEST full: {R.iloc[0].to_dict()}")
