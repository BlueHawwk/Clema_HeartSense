"""Reliable-mode comparison (what a new user would see): per activity coverage and MAE of seconds flagged reliable
(D<=0.6 & conf>=0.3), plus share of seconds that are WRONG (>10 bpm) but flagged reliable (dangerous)."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[2]
names = sys.argv[1:]
rows = []
for n in names:
    df = pd.read_csv(LAB / f"results/tables/bench_{n}.csv").dropna(subset=["ref"])
    df["rel"] = (df.D.fillna(0) <= 0.6) & (df.conf >= 0.3)
    df["e"] = (df.hr - df.ref).abs()
    r = {"algo": n}
    for a in ("sitting", "standing", "walking", "marching", "walk_fast", "stand_sit"):
        g = df[(df.activity == a) & df.rec_id.isin(["R01", "R02", "R03", "R04", "R06", "R07", "R08", "R09"])]
        gr = g[g.rel]
        r[a] = f"{gr.e.mean():.1f}@{len(gr) / max(len(g), 1):.0%}"
    dev = df[~df.rec_id.isin(["R05", "R10"])]
    r["wrong_but_reliable_%"] = round(100 * ((dev.e > 10) & dev.rel).mean(), 2)
    r["reliable_MAE_all"] = round(dev[dev.rel].e.mean(), 2)
    t = df[df.rec_id.isin(["R05", "R10"])]
    r["TEST_rel"] = f"{t[t.rel].e.mean():.1f}@{t.rel.mean():.0%}"
    rows.append(r)
pd.set_option("display.width", 250); print(pd.DataFrame(rows).to_string(index=False))
