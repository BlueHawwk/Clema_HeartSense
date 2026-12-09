"""Experiment engine for the SCT family. Every run is appended to experiments/history/registry.csv.

Data protocol: DEV = R01-R04, R06-R09 (sessions S01-S04, S06, S07). TEST = R05 (S05), R10 (S08) -> locked, used once
at the very end. Polar lag is fixed on DEV (fit_lag) and then frozen in experiments/configs/protocol.json.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

LAB = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB))
from src.data.loader import load_all  # noqa: E402
from src.evaluation import metrics as M  # noqa: E402
from src.methods import spectral_tracker as ST  # noqa: E402
from experiments.runners.precompute import load as load_pre  # noqa: E402

DEV = ["R01", "R02", "R03", "R04", "R06", "R07", "R08", "R09"]
TEST = ["R05", "R10"]
ACTS = ["sitting", "standing", "walking", "walk_fast", "marching", "stand_sit"]
REG = LAB / "experiments/history/registry.csv"
PROTO = LAB / "experiments/configs/protocol.json"
_SEGS = {}


def segments():
    if not _SEGS:
        for s in load_all(12):
            _SEGS[s.seg_id] = s
    return list(_SEGS.values())


def git_rev():
    try:
        return subprocess.check_output(["git", "-C", str(LAB), "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:
        return "nogit"


def run(params, pres, method="sct"):
    rows = []
    for pre in pres:
        t, hr, conf = ST.estimate(pre, params)
        rows.append(pd.DataFrame(dict(seg_id=pre["seg_id"], rec_id=pre["rec_id"], session=pre["session"],
                                      t=t, hr=hr, conf=conf)))
    return pd.concat(rows, ignore_index=True)


def lag():
    return json.loads(PROTO.read_text())["polar_lag_s"] if PROTO.exists() else 0.0


def evaluate(est, lag_s=None):
    df = M.attach_reference(est, segments(), lag() if lag_s is None else lag_s)
    return df, M.report(df, ("activity",))


def flat(rep):
    out = {}
    for _, r in rep.iterrows():
        a = r["activity"]
        for k in ("mae", "coverage", "within5", "octave"):
            out[f"{a}_{k}"] = r[k]
    return out


def log(name, question, params, rep, extra=None, split="DEV"):
    REG.parent.mkdir(parents=True, exist_ok=True)
    pj = json.dumps(params, sort_keys=True, default=list)
    row = dict(exp_id=f"E{int(time.time() * 1000) % 10 ** 10}_{hashlib.md5(pj.encode()).hexdigest()[:6]}",
               time=time.strftime("%Y-%m-%d %H:%M:%S"), name=name, question=question, split=split,
               commit=git_rev(), lag_s=lag(), params=pj, **flat(rep), **(extra or {}))
    df = pd.DataFrame([row])
    if REG.exists():
        old = pd.read_csv(REG)
        df = pd.concat([old, df], ignore_index=True)
    df.to_csv(REG, index=False)
    return row


def short(rep):
    r = rep.set_index("activity")
    keys = [a for a in ACTS + ["ALL"] if a in r.index]
    return " | ".join(f"{a[:6]} {r.loc[a, 'mae']:.1f}/{r.loc[a, 'within5']:.2f}/{r.loc[a, 'coverage']:.2f}" for a in keys)


def score(rep):
    """selection score: mean + worst MAE over sitting/standing/walking (+marching with half weight)"""
    r = rep.set_index("activity")["mae"]
    main = [r.get(a, np.nan) for a in ("sitting", "standing", "walking")]
    return float(0.5 * np.nanmean(main) + 0.5 * np.nanmax(main) + 0.25 * r.get("marching", 0))


def score2(rep):
    """iteration-2 selection score (user goal: ALL activities incl. marching and fast walking):
    0.5 * mean + 0.5 * worst MAE over sitting, standing, walking, marching, walk_fast."""
    r = rep.set_index("activity")["mae"]
    v = [r.get(a, np.nan) for a in ("sitting", "standing", "walking", "marching", "walk_fast")]
    return float(0.5 * np.nanmean(v) + 0.5 * np.nanmax(v))
