"""Iteration 6c: how many chest accelerometers does v6 need? All 7 subsets of {chest-1, chest-2, chest-3 (device)}.

Heart rate (batch v6 H3, rebuilt for each subset, nothing else changed):
  - moving pool: z 20-60 and z 30-80 of the subset + matched filter summed over the subset (generic template, never
    the wearer's own session, exactly as in the cache);
  - rest pool: + the 8 filterbank bands of the subset;
  - motion level and cadence from |a| 0.7-4 Hz of the subset only.
  The full subset reproduces v6 exactly (checked below). Frames go to results/tables/full/frames/S_*__tail.csv, so
  full_report.py compares them with v6 (block bootstrap).
Activity and steps: the live engine (../live/heartsense_live) streamed with the dropped sensors set to 0.000, which the
  firmware uses for 'missing'; only the activity outputs are used from that run (activity.py does not depend on the
  matched filter). Compared with the evaluation labels and with the 3-sensor steps.
Writes results/tables/full/sensor_subsets_{hr,activity}.csv.
"""
import itertools
import pickle
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.ndimage import uniform_filter1d
from scipy.signal import fftconvolve

LAB = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(LAB)); sys.path.insert(0, str(LAB.parent / "live"))
from src.bench import core as C
from src.bench.features import _band
from src.full import common as FC
from src.full.f42_back_sensor import _maps, _near, _sqi

OUT = LAB / "results/tables/full"
NAMES = {0: "1", 1: "2", 2: "3"}
SUBSETS = [s for k in (3, 2, 1) for s in itertools.combinations((0, 1, 2), k)]
TEMPL = pickle.load(open(LAB / "data/processed/windows/e18_templates.pkl", "rb"))
SESS = {"R01": "S01", "R02": "S02", "R03": "S03", "R04": "S04", "R05": "S05", "R06": "S06", "R07": "S07", "R08": "S07",
        "R09": "S07", "R10": "S08", **{f"R{i}": "S09" for i in range(11, 17)}, "R17": "S10"}


def generic_for(rec):
    """identical to experiments/runners/bench_build.py: mean of the templates of OTHER sessions."""
    others = [v for r, v in TEMPL.items() if v is not None and SESS[r] != SESS[rec]]
    ref = others[0]; acc = []
    for T in others:
        xc = sum(np.correlate(T[:, c], ref[:, c], "full") for c in range(3))
        acc.append(np.roll(T, -(int(np.argmax(xc)) - (len(T) - 1)), axis=0))
    G = np.mean(acc, 0)
    return G / np.linalg.norm(G)


def name(S):
    return "S_chest" + "+".join(NAMES[s] for s in S)


def hr_job(sid):
    warnings.simplefilter("ignore")
    ctx = FC.Ctx(sid)
    c = ctx.c
    T = generic_for(c["rec_id"])
    y20 = _band(ctx.seg.acc[:, :3, 2], 20, 60)
    yz = np.nan_to_num(y20)
    conv = [fftconvolve(yz[:, k], T[::-1, k], mode="same") for k in range(3)]
    out = {}
    for S in SUBSETS:
        S = list(S)
        mf = sum(conv[k] for k in S)
        mf = np.sqrt(np.maximum(uniform_filter1d(mf ** 2, 20), 0))[::10, None].astype(np.float32)[:len(c["t"])]
        cm = dict(c); cm["low"] = c["low"][:, S]
        mot, Ms = C.motion_feats(cm)
        moving = mot > 0.3
        near = _near(FC.G[np.argmax(Ms, 1)], moving)
        mv = np.concatenate([c["rms_b20"][:, S], c["rms_b30"][:, S], mf], 1).astype(float)
        fb = c["fb"][:, [b * 3 + s for b in range(8) for s in S]]
        rs = np.concatenate([mv, fb], 1).astype(float)
        Fm, hm = _sqi(_maps(ctx, mv), near)
        Fr, hr_ = _sqi(_maps(ctx, rs), near)
        F, has = np.where(moving[:, None], Fm, Fr), hm | hr_
        hr, conf, D = C.tail(F, has, mot, Ms)
        f = C.frame(c, np.where(has, hr, np.nan), conf, D)
        f["moving"] = moving
        out[name(S)] = f
    return out


def act_job(seg_id):
    from heartsense_live.engine import HRv6Engine
    from src.data.loader import load_recording
    s = next(x for x in load_recording(seg_id.split("_")[0]) if x.seg_id == seg_id)
    res = []
    for S in SUBSETS:
        acc = np.nan_to_num(s.acc.copy())
        for k in range(3):
            if k not in S:
                acc[:, k] = 0.0
        acc[:, 3] = 0.0
        rows = np.column_stack([np.round(s.t * 1e6), acc.reshape(-1, 12)])
        eng = HRv6Engine(); out = []
        for a in range(0, len(rows), 500):
            out += eng.push(rows[a:a + 500])
        d = pd.DataFrame(out)
        if d.empty:
            continue
        idx = np.clip(np.round(d.t_s.to_numpy() * 500).astype(int) - 1, 0, len(s.t) - 1)
        res.append(pd.DataFrame(dict(seg_id=seg_id, rec_id=s.rec_id, subset=name(S), t_s=d.t_s, activity_pred=d.activity,
                                     steps=d.steps_per_min, label=s.activity[idx])))
    return pd.concat(res) if res else None


def main():
    segs = FC.segment_ids()
    R = Parallel(n_jobs=10)(delayed(hr_job)(s) for s in segs)
    fr = LAB / "results/tables/full/frames"
    for S in SUBSETS:
        n = name(S)
        d = pd.concat([r[n] for r in R], ignore_index=True)
        if len(S) < 3:
            d.drop(columns="moving").to_csv(fr / f"{n}__tail.csv", index=False)
        else:
            v6 = pd.concat([pd.read_csv(fr / "v6_H3__tail.csv")], ignore_index=True)
            diff = np.nanmax(np.abs(d.hr.to_numpy() - v6.hr.to_numpy()))
            print("full subset reproduces v6: max |hr difference| =", diff)
    # reliability per subset (v6 rule: dominance <= 0.6 and conf >= 0.35)
    rows = []
    groups = {"OLD": [f"R{i:02d}" for i in range(1, 11)], "NEW": [f"R{i}" for i in range(11, 17)], "LIVE": ["R17"]}
    for S in SUBSETS:
        n = name(S)
        d = pd.concat([r[n] for r in R], ignore_index=True).dropna(subset=["ref"])
        d["e"] = (d.hr - d.ref).abs(); rel = (d.D <= 0.6) & (d.conf >= 0.35)
        for g, recs in groups.items():
            for st in ("all", "moving"):
                k = d.rec_id.isin(recs) & (d.moving if st == "moving" else True)
                rows.append(dict(subset=n, n_sensors=len(S), group=g, state=st, mae=round(d.e[k].mean(), 2),
                                 within5=round((d.e[k] <= 5).mean(), 3), share_reliable=round(rel[k].mean(), 3),
                                 mae_reliable=round(d.e[k & rel].mean(), 2)))
    H = pd.DataFrame(rows)
    H.to_csv(OUT / "sensor_subsets_hr.csv", index=False)
    A = pd.concat([a for a in Parallel(n_jobs=10)(delayed(act_job)(s) for s in segs) if a is not None], ignore_index=True)
    A["label"] = A.label.replace({"walk_fast": "fast walking"})
    full = A[A.subset == "S_chest1+2+3"][["seg_id", "t_s", "steps"]].rename(columns={"steps": "steps_full"})
    A = A.merge(full, on=["seg_id", "t_s"], how="left")
    rows = []
    for n, g in A.groupby("subset", sort=False):
        k = g.label.isin(["sitting", "standing", "walking", "fast walking"])
        both = g.steps.notna() & g.steps_full.notna()
        r = dict(subset=n, activity_accuracy=round((g.activity_pred[k] == g.label[k]).mean(), 3),
                 steps_median_abs_diff_vs_3=round((g.steps - g.steps_full)[both].abs().median(), 1),
                 steps_within5_vs_3=round(((g.steps - g.steps_full)[both].abs() <= 5).mean(), 3))
        for lab in ("sitting", "standing", "walking", "fast walking"):
            kk = g.label == lab
            r[lab] = round((g.activity_pred[kk] == lab).mean(), 3)
        rows.append(r)
    Act = pd.DataFrame(rows)
    Act.to_csv(OUT / "sensor_subsets_activity.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print(H.pivot_table(index="subset", columns=["group", "state"], values="mae", sort=False).to_string())
    print(H.pivot_table(index="subset", columns=["group", "state"], values="share_reliable", sort=False).to_string())
    print(Act.to_string(index=False))


if __name__ == "__main__":
    main()
