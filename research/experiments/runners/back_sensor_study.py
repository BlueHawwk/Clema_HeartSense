"""Iteration 6b, part 2: what does the back sensor see, and can it make the 'reliable' flag of v6 more trustworthy?

(a) Visibility: per 10 s window, the off-cadence argmax of the ACF score of one channel is a 'hit' if it lies within
    +-5 BPM of the Polar (lag 3 s). Chest z 20-60 Hz (best of the 3 chest sensors) vs back z / x / y 20-60 Hz and the
    best back filterbank band, per activity and group.
(b) Back confirmation: 'agree' = the best back channel's off-cadence argmax lies within +-5 BPM of the v6 estimate.
    Rules for the reliable flag:
      R0  v6 (dominance <= 0.6 and conf >= 0.35)
      R1  R0 and (at rest, or the back agrees, or the back is missing)      - stricter
      R2  R0 or (back agrees and conf >= 0.2)                               - looser
    Reported: share of seconds marked reliable and the MAE on them.
Writes results/tables/full/back_visibility.csv, back_reliability.csv.
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

LAB = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(LAB))
from src.full import common as FC, f00_v6, f42_back_sensor as K

OUT = LAB / "results/tables/full"
GROUPS = {"OLD (R01-R07, back present)": [f"R{i:02d}" for i in range(1, 8)], "NEW (R11-R16)": [f"R{i}" for i in range(11, 17)],
          "LIVE (R17)": ["R17"]}


def argmax_off(per, near):
    P = np.where(near[:, None, :], -np.inf, np.nan_to_num(per, nan=-np.inf))
    a = FC.G[np.argmax(P, 2)].astype(float)
    a[~np.isfinite(per).all(2)] = np.nan
    return a                                                              # (nw, C)


def job(sid):
    warnings.simplefilter("ignore")
    ctx = FC.Ctx(sid)
    near = K._near(ctx.cad, ctx.moving)
    c = ctx.c
    B = K._back(ctx)
    chest = argmax_off(K._maps(ctx, c["rms_b20"][:, :3].astype(float)), near)
    back = argmax_off(K._maps(ctx, np.concatenate([B["zb"][:, :1], B["xy"]], 1).astype(float)), near)
    Pfb = K._maps(ctx, B["fb"].astype(float))
    _, tail = FC.frames(ctx, f00_v6.run(ctx))
    d = tail.copy()
    for j, n in enumerate(["chest1", "chest2", "chest3"]):
        d[f"am_{n}"] = chest[:, j]
    for j, n in enumerate(["back_z", "back_x", "back_y"]):
        d[f"am_{n}"] = back[:, j]
    # best back channel = highest off-cadence peak among back z/x/y and back filterbank
    Pall = np.concatenate([K._maps(ctx, np.concatenate([B["zb"][:, :1], B["xy"]], 1).astype(float)), Pfb], 1)
    q = np.where(near[:, None, :], -np.inf, np.nan_to_num(Pall, nan=-np.inf)).max(2)
    bi = np.argmax(q, 1)
    am_best = argmax_off(Pall[np.arange(len(Pall)), bi][:, None, :], near)[:, 0]
    fi = np.argmax(q[:, 3:], 1)
    am_fb = argmax_off(Pfb[np.arange(len(Pfb)), fi][:, None, :], near)[:, 0]
    d["am_back_best"] = am_best
    d["am_back_fb_best"] = am_fb
    d["moving"] = ctx.moving
    d["back_ok"] = np.isfinite(am_best)
    return d


def main():
    D = pd.concat(Parallel(n_jobs=10)(delayed(job)(s) for s in FC.segment_ids()), ignore_index=True)
    D = D.dropna(subset=["ref"])
    D["state"] = np.where(D.moving, "moving", "rest")
    rows = []
    chans = ["chest1", "chest2", "chest3", "back_z", "back_x", "back_y", "back_fb_best", "back_best"]
    for g, recs in GROUPS.items():
        x = D[D.rec_id.isin(recs) & D.back_ok]
        for st in ("rest", "moving"):
            y = x[x.state == st]
            r = dict(group=g, state=st, seconds=len(y))
            for ch in chans:
                r[ch] = round((np.abs(y[f"am_{ch}"] - y.ref) <= 5).mean(), 3)
            rows.append(r)
    V = pd.DataFrame(rows)
    V.to_csv(OUT / "back_visibility.csv", index=False)

    D["e"] = (D.hr - D.ref).abs()
    D["agree"] = np.abs(D.am_back_best - D.hr) <= 5
    R0 = (D.D <= 0.6) & (D.conf >= 0.35)
    rules = {"R0 v6": R0, "R1 v6 and back agrees (when moving)": R0 & (~D.moving | D.agree | ~D.back_ok),
             "R2 v6 or (back agrees and conf>=0.2)": R0 | (D.agree & (D.conf >= 0.2))}
    rows = []
    for g, recs in {**GROUPS, "OLD all (R01-R10)": [f"R{i:02d}" for i in range(1, 11)]}.items():
        m = D.rec_id.isin(recs)
        for name, rel in rules.items():
            for st in ("all", "moving"):
                k = m & (D.moving if st == "moving" else True)
                rows.append(dict(group=g, rule=name, state=st, share_reliable=round(rel[k].mean(), 3),
                                 mae_reliable=round(D.e[k & rel].mean(), 2), mae_unreliable=round(D.e[k & ~rel].mean(), 2),
                                 within5_reliable=round((D.e[k & rel] <= 5).mean(), 3)))
    R = pd.DataFrame(rows)
    R.to_csv(OUT / "back_reliability.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 20)
    print(V.to_string(index=False)); print(); print(R.to_string(index=False))


if __name__ == "__main__":
    main()
