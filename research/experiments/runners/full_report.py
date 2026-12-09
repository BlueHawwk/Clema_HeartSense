"""Summary of the full-implementation benchmark vs v6 (block bootstrap, 60 s blocks, 2000 resamples).

Groups: OLD = R01-R10 (+-2 g, over the shirt; DEV = R01-R04, R06-R09; TEST = R05, R10), NEW = R11-R16 (+-4 g, on body),
LIVE = R17. Error = |hr - Polar(t - 3 s)|. 'cov' = share of seconds with an output (native methods may abstain).
Writes results/tables/full/summary.csv and prints a table.
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(LAB))
from src.bench import core as C

FR = LAB / "results/tables/full/frames"
GROUPS = {"OLD": [f"R{i:02d}" for i in range(1, 11)], "NEW": [f"R{i}" for i in range(11, 17)], "LIVE": ["R17"]}
ACTS = ["sitting", "standing", "walking", "marching", "walk_fast"]


def load(name):
    d = pd.read_csv(FR / f"{name}.csv", low_memory=False)
    d = d.dropna(subset=["ref"]).copy()
    d["e"] = (d.hr - d.ref).abs()
    d["blk"] = d.seg_id + "_" + (d.t // 60).astype(int).astype(str)
    return d


def boot(base, cand, rng):
    m = base.merge(cand[["seg_id", "t", "e"]], on=["seg_id", "t"], suffixes=("_b", "_c")).dropna(subset=["e_b", "e_c"])
    if len(m) < 30:
        return np.nan, np.nan, np.nan
    m["d"] = m.e_c - m.e_b
    bl = m.groupby("blk")["d"].agg(["sum", "size"]).to_numpy()
    idx = rng.integers(0, len(bl), (2000, len(bl)))
    bs = bl[idx, 0].sum(1) / bl[idx, 1].sum(1)
    return m.d.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def row(name, d, base):
    rng = np.random.default_rng(0)
    r = dict(variant=name.split("__")[0], mode=name.split("__")[1])
    dev = d[d.rec_id.isin(C.DEV)]
    per = [dev[dev.activity == a].e.mean() for a in ACTS]
    r["score2_DEV"] = round(0.5 * np.nanmean(per) + 0.5 * np.nanmax(per), 2)
    for g, recs in GROUPS.items():
        x = d[d.rec_id.isin(recs)]
        r[f"{g}_mae"] = round(x.e.mean(), 2)
        r[f"{g}_cov"] = round(x.hr.notna().mean(), 3) if len(x) else np.nan
        if base is not None:
            md, lo, hi = boot(base[base.rec_id.isin(recs)], x, rng)
            r[f"{g}_vs_v6"] = f"{md:+.2f} [{lo:+.2f};{hi:+.2f}]" if np.isfinite(md) else ""
    for a in ACTS:
        r[f"OLD_{a}"] = round(d[d.rec_id.isin(GROUPS["OLD"]) & (d.activity == a)].e.mean(), 2)
    for a in ("sitting", "standing", "walking", "walk_fast"):
        r[f"NEW_{a}"] = round(d[d.rec_id.isin(GROUPS["NEW"]) & (d.activity == a)].e.mean(), 2)
    for t in C.TEST:
        r[f"TEST_{t}"] = round(d[d.rec_id == t].e.mean(), 2)
    return r


if __name__ == "__main__":
    base = load("v6_H3__tail")
    names = sorted(p.stem for p in FR.glob("*.csv"))
    rows = [row(n, load(n), None if n == "v6_H3__tail" else base) for n in names]
    T = pd.DataFrame(rows)
    rt = pd.read_csv(LAB / "results/tables/full/runtime.csv")
    T = T.merge(rt[["variant", "ms_per_signal_s"]], on="variant", how="left").sort_values(["NEW_mae"])
    T.to_csv(LAB / "results/tables/full/summary.csv", index=False)
    pd.set_option("display.width", 320); pd.set_option("display.max_columns", 40)
    cols = ["variant", "mode", "score2_DEV", "OLD_mae", "OLD_vs_v6", "NEW_mae", "NEW_vs_v6", "LIVE_mae", "LIVE_vs_v6",
            "OLD_cov", "NEW_cov", "ms_per_signal_s"]
    print(T[[c for c in cols if c in T]].to_string(index=False))
