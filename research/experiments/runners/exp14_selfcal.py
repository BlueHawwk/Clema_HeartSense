"""E14: personalised (self-calibrated) prior, H21. Fixed a-priori design: tau=120 s, conf>=0.3, D<=0.5 for calibration;
prior s_p=25, d_thr=0.7 from E11. Variants: beta_move 1.0 vs 0.5, calibrate on/off. DEV with LOSO-trained prior;
TEST = 3rd access (reported, not used for choice)."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(LAB))
from experiments import sct_lab as X
from src.methods import physio_prior as PP
from src.evaluation import metrics as M

V1 = json.loads((LAB / "experiments/configs/final_sct.json").read_text())["params"]
V1 = {k: tuple(v) if isinstance(v, list) else v for k, v in V1.items()}
allp = X.load_pre(10); segs = {s.seg_id: s for s in X.segments()}
def ref(pre):
    s = segs[pre["seg_id"]]; i = np.clip(np.round((pre["t"] + X.lag() - s.t[0]) * 500).astype(int), 0, len(s.t) - 1)
    return s.polar[i]
dev = [p for p in allp if p["rec_id"] in X.DEV]
models = {}
def model_for(p):
    key = p["session"] if p["rec_id"] in X.DEV else "ALL_DEV"
    if key not in models:
        tr = [q for q in dev if q["session"] != key]; models[key] = PP.fit(tr, [ref(q) for q in tr])
    return models[key]
for bm in (1.0, 0.5):
    for cal in (False, True):
        rows = []
        for p in allp:
            t, hr, conf, src, mu = PP.estimate_v3(p, {**V1, "beta_move": bm}, model_for(p), calibrate=cal)
            rows.append(pd.DataFrame(dict(seg_id=p["seg_id"], rec_id=p["rec_id"], session=p["session"], t=t, hr=hr, conf=conf, source=src)))
        df = M.attach_reference(pd.concat(rows, ignore_index=True), X.segments(), X.lag())
        dv, ts = df[df.rec_id.isin(X.DEV)], df[df.rec_id.isin(X.TEST)]
        rd, rt = M.report(dv, ("activity",)), M.report(ts, ("rec_id",))
        X.log(f"selfcal_bm{bm}_cal{int(cal)}", "E14 personalised prior (DEV LOSO prior)", dict(beta_move=bm, calibrate=cal), rd, dict(score2=X.score2(rd)))
        print(f"bm {bm} cal {cal}: DEV score2 {X.score2(rd):.2f} | {X.short(rd)}")
        print("      TEST(3rd access):", " | ".join(f"{r.rec_id} {r.mae:.1f}/{r.within5:.2f}" for r in rt.itertuples()), flush=True)
        if bm == 0.5 and cal:
            df.to_csv(LAB / "results/tables/e14_v3_estimates.csv", index=False)
