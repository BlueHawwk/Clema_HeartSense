"""E15: robustness to a NEW PERSON (proxy). Leave-one-DAY-out for the learned prior: sessions recorded on the same day
(S06,S07,S08 on 2026-12-03) are treated as possibly the same person and excluded together.
Compares: v1 (no learned component), v3 (prior + self-calibration), v3 without calibration, v3 with prior shrunk to
a constant population mean (no motion regression)."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(LAB))
from experiments import sct_lab as X
from src.methods import spectral_tracker as ST
from src.methods import physio_prior as PP
from src.evaluation import metrics as M

V1 = json.loads((LAB / "experiments/configs/final_sct.json").read_text())["params"]
V1 = {k: tuple(v) if isinstance(v, list) else v for k, v in V1.items()}
DAY = {"S01": "11-17", "S02": "11-24", "S03": "11-26", "S04": "11-27", "S05": "12-01", "S06": "12-03", "S07": "12-03", "S08": "12-03"}
allp = X.load_pre(10); segs = {s.seg_id: s for s in X.segments()}
def ref(p):
    s = segs[p["seg_id"]]; i = np.clip(np.round((p["t"] + X.lag() - s.t[0]) * 500).astype(int), 0, len(s.t) - 1); return s.polar[i]
dev = [p for p in allp if p["rec_id"] in X.DEV]
models = {}
def model_for(p):
    day = DAY[p["session"]]
    if day not in models:
        tr = [q for q in dev if DAY[q["session"]] != day]; models[day] = PP.fit(tr, [ref(q) for q in tr])
    return models[day]
class Const:
    def __init__(self, m): self.m = m
    def predict(self, X): return np.full(len(X), self.m)
res = {}
for name in ("v1", "v3", "v3_nocal", "v3_constprior"):
    rows = []
    for p in allp:
        if name == "v1":
            t, hr, conf = ST.estimate(p, V1)
        else:
            m = model_for(p) if name != "v3_constprior" else Const(110.0)
            t, hr, conf, src, mu = PP.estimate_v3(p, {**V1, "beta_move": 0.5}, m, calibrate=(name != "v3_nocal"))
        rows.append(pd.DataFrame(dict(seg_id=p["seg_id"], rec_id=p["rec_id"], session=p["session"], t=t, hr=hr, conf=conf)))
    df = M.attach_reference(pd.concat(rows, ignore_index=True), X.segments(), X.lag())
    rep = M.report(df[df.rec_id.isin(X.DEV)], ("activity",))
    X.log(f"lodo_{name}", "E15 leave-one-day-out prior (new-person proxy)", {"variant": name}, rep, dict(score2=X.score2(rep)), split="DEV-LODO")
    rt = M.report(df[df.rec_id.isin(X.TEST)], ("rec_id",)).set_index("rec_id")["mae"].round(1).to_dict()
    print(f"{name:14s} score2 {X.score2(rep):5.2f} | {X.short(rep)} | TEST {rt}", flush=True)
