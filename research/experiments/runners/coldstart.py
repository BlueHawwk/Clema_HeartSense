"""Deployment test: cold start of HREngine at many offsets (every 45 s) inside each segment; 150 s of data per run.
Metrics per activity at start: MAE in seconds 10-40 / 40-90 / 90-150 after start, share of runs still wrong (>10 bpm)
at 90-150 s ('stuck'), time to first reliable reading."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from joblib import Parallel, delayed
LAB = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(LAB))
from experiments import sct_lab as X
from src.engine.hr_engine import HREngine, Config

def runs_for(seg, cfg_kw):
    raw = np.column_stack([np.round(seg.t * 1e6), np.nan_to_num(seg.acc.reshape(-1, 12))])
    out = []
    for start in range(0, max(1, len(raw) - 150 * 500), 45 * 500):
        eng = HREngine(Config(**cfg_kw))
        part = raw[start:start + 150 * 500]
        res = []
        for a in range(0, len(part), 500):
            res += eng.push(part[a:a + 500])
        act = seg.activity[start + 5000]
        for r in res:
            ti = int(start + r["t_s"] * 500 - 3 * 500)
            ref = seg.polar[min(max(ti, 0), len(seg.polar) - 1)]
            out.append(dict(seg=seg.seg_id, start=start, act=act, dt=r["t_s"], hr=r["hr"], ref=ref, rel=r["reliable"]))
    return out

def evaluate(cfg_kw, label):
    segs = [s for s in X.segments() if s.duration > 160]
    res = Parallel(n_jobs=8)(delayed(runs_for)(s, cfg_kw) for s in segs)
    d = pd.DataFrame([r for rr in res for r in rr]).dropna(subset=["ref"])
    d["e"] = (d.hr - d.ref).abs()
    d["phase"] = pd.cut(d.dt, [0, 40, 90, 151], labels=["10-40s", "40-90s", "90-150s"])
    tab = d.groupby(["act", "phase"], observed=True).e.mean().unstack().round(1)
    late = d[d.phase == "90-150s"].groupby(["act", "seg", "start"]).e.mean()
    tab["stuck_runs%"] = (late > 10).groupby("act").mean().mul(100).round(0)
    first_rel = d[d.rel].groupby(["act", "seg", "start"]).dt.min()
    tab["t_first_reliable_s(median)"] = first_rel.groupby("act").median()
    print(f"== {label}\n{tab.to_string()}", flush=True)
    return tab

if __name__ == "__main__":
    evaluate({}, "v4 default (prior N(90,30), mix 0.01)")
