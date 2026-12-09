"""Iteration 7: tune the transition mechanisms of src/full/tracker_tr.py, then pick a reliability rule.

Protocol (R17 = the live session where the problem was seen is NOT used for any choice):
  - selection set = DEV (R01-R04, R06-R09) + NEW (R11-R16);
  - objective = mean of [DEV score2 / v6 DEV score2, NEW MAE / v6 NEW MAE, DEV 'fast-change' MAE / v6 value],
    where 'fast-change' = seconds with |Polar change over 5 s| >= 5 BPM (the transitions);
  - reported afterwards on TEST (R05, R10) and LIVE (R17) with a block bootstrap vs v6.
Steps:  python -I experiments/runners/transitions_tune.py cache | grid | final
"""
import itertools
import pickle
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

LAB = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(LAB))
from src.bench import core as C, v6
from src.full import common as FC, tracker_tr as TT

CACHE = LAB / "data/processed/full/v6_evidence.pkl"
OUT = LAB / "results/tables/full"
SEL_DEV = [r for r in C.DEV]
NEW = [f"R{i}" for i in range(11, 17)]
ACTS = ["sitting", "standing", "walking", "marching", "walk_fast"]


def _one(sid):
    warnings.simplefilter("ignore")
    ctx = FC.Ctx(sid)
    F, has, _ = v6.evidence(ctx.c, "H3")
    sk = C.frame(ctx.c, np.zeros(ctx.nw), np.zeros(ctx.nw))[["seg_id", "rec_id", "session", "t", "ref", "activity"]]
    return sid, dict(F=F.astype(np.float32), has=has, mot=ctx.mot, Ms=ctx.Ms, fm=TT.fast_motion(ctx.c, ctx.starts), sk=sk)


def build_cache():
    CACHE.parent.mkdir(parents=True, exist_ok=True)
    pickle.dump(dict(Parallel(n_jobs=10)(delayed(_one)(s) for s in FC.segment_ids())), open(CACHE, "wb"))


def run(E, p):
    fr = []
    for sid, x in E.items():
        hr, conf, D, f = TT.tail(x["F"].astype(float), x["has"], x["mot"], x["Ms"], x["fm"], p)
        d = x["sk"].copy(); d["hr"] = np.where(x["has"], hr, np.nan); d["conf"] = conf; d["D"] = D
        for k, v in f.items():
            if k not in ("D", "conf"):
                d[k] = v
        fr.append(d)
    d = pd.concat(fr, ignore_index=True)
    d["e"] = (d.hr - d.ref).abs()
    d["dref"] = d.groupby("seg_id").ref.transform(lambda r: r.diff(5).abs())
    return d


def metrics(d):
    dev = d[d.rec_id.isin(SEL_DEV)]
    per = [dev[dev.activity == a].e.mean() for a in ACTS]
    new = d[d.rec_id.isin(NEW)]
    fc = d[d.rec_id.isin(SEL_DEV + NEW) & (d.dref >= 5)]
    return dict(score2=0.5 * np.nanmean(per) + 0.5 * np.nanmax(per), new=new.e.mean(), fast=fc.e.mean(),
                test=d[d.rec_id.isin(C.TEST)].e.mean(), live=d[d.rec_id == "R17"].e.mean(),
                live_fast=d[(d.rec_id == "R17") & (d.dref >= 5)].e.mean())


def grid():
    E = pickle.load(open(CACHE, "rb"))
    base = metrics(run(E, {}))
    cfgs = [{}]
    for thr, dur, sig in itertools.product((0.5, 0.7, 1.0), (10, 20, 30), (4.0, 6.0, 9.0)):
        cfgs.append(dict(cp=True, cp_thr=thr, cp_dur=dur, cp_sig=sig))
    for thr, n, sig, mix in itertools.product((0.15, 0.25, 0.4), (1, 2, 3), (4.0, 6.0, 9.0), (0.01, 0.05)):
        cfgs.append(dict(sur=True, sur_thr=thr, sur_n=n, sur_sig=sig, sur_mix=mix))
    for sr, sm in ((2.0, 3.0), (2.0, 4.0), (1.5, 4.0), (3.0, 4.0)):
        cfgs.append(dict(sr=sr, sm=sm))

    def ev(p):
        m = metrics(run(E, p))
        m["obj"] = np.mean([m["score2"] / base["score2"], m["new"] / base["new"], m["fast"] / base["fast"]])
        return {**{"cfg": repr(p)}, **m}
    R = pd.DataFrame(Parallel(n_jobs=10)(delayed(ev)(p) for p in cfgs)).sort_values("obj")
    R.to_csv(OUT / "transitions_grid.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 120)
    print(R.head(15).round(3).to_string(index=False))
    print(R[R.cfg == "{}"].round(3).to_string(index=False))


if __name__ == "__main__":
    {"cache": build_cache, "grid": grid}[sys.argv[1]]()
