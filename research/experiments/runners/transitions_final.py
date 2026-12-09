"""Iteration 7: final comparison of the transition candidates with v6 (block bootstrap, 60 s blocks, 2000 resamples),
on every group, on the fast-change seconds (|Polar change over 5 s| >= 5 BPM) and per activity.
Candidates were pre-selected on DEV + NEW only (transitions_tune.py, transitions_window.py).
Writes frames to results/tables/full/frames/T*__tail.csv and results/tables/full/transitions_final.csv."""
import pickle, sys
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(LAB)); sys.path.insert(0, str(LAB / "experiments/runners"))
import transitions_tune as T
from src.full.tracker_tr import boost_from_cp, TR
FR = LAB / "results/tables/full/frames"


def sw(x, w="F8", thr=1.0, dur=10):
    b = boost_from_cp(x["fm"], {**TR, "cp": True, "cp_thr": thr, "cp_dur": dur})
    return np.where(b[:, None], x[w], x["F"])


CANDS = {
    "T1_tracker_boost_after_motion_change": (lambda x: x["F"], dict(cp=True, cp_thr=1.0, cp_dur=10, cp_sig=4.0)),
    "T2_8s_window_after_motion_change": (lambda x: sw(x), {}),
    "T3_T1+T2": (lambda x: sw(x), dict(cp=True, cp_thr=1.0, cp_dur=10, cp_sig=4.0)),
    "T4_6s_window_after_motion_change": (lambda x: sw(x, "F6"), {}),
}


def boot(m, rng):
    bl = m.groupby("blk")["d"].agg(["sum", "size"]).to_numpy()
    if len(bl) < 3:
        return np.nan, np.nan
    idx = rng.integers(0, len(bl), (2000, len(bl)))
    bs = bl[idx, 0].sum(1) / bl[idx, 1].sum(1)
    return np.percentile(bs, 2.5), np.percentile(bs, 97.5)


if __name__ == "__main__":
    E = pickle.load(open(T.CACHE, "rb"))
    base = T.run(E, {})
    groups = {"DEV": T.SEL_DEV, "NEW": T.NEW, "TEST": ["R05", "R10"], "LIVE R17": ["R17"]}
    rows = []
    for name, (fn, p) in CANDS.items():
        d = T.run({s: {**x, "F": fn(x)} for s, x in E.items()}, p)
        d[["seg_id", "rec_id", "session", "t", "hr", "conf", "ref", "activity", "D"]].to_csv(FR / f"{name}__tail.csv", index=False)
        m = base[["seg_id", "t", "rec_id", "e", "dref", "activity"]].merge(d[["seg_id", "t", "e"]], on=["seg_id", "t"], suffixes=("_b", "_c")).dropna(subset=["e_b", "e_c"])
        m["d"] = m.e_c - m.e_b; m["blk"] = m.seg_id + "_" + (m.t // 60).astype(int).astype(str)
        rng = np.random.default_rng(0)
        for g, recs in groups.items():
            for sub, k in (("all", m.rec_id.isin(recs)), ("fast change", m.rec_id.isin(recs) & (m.dref >= 5))):
                x = m[k]; lo, hi = boot(x, rng)
                rows.append(dict(candidate=name, group=g, seconds=sub, v6=round(x.e_b.mean(), 2), cand=round(x.e_c.mean(), 2),
                                 diff=f"{x.d.mean():+.2f} [{lo:+.2f};{hi:+.2f}]"))
    R = pd.DataFrame(rows); R.to_csv(LAB / "results/tables/full/transitions_final.csv", index=False)
    pd.set_option("display.width", 200); print(R.to_string(index=False))
