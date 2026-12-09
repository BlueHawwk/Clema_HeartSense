"""E06: candidate ranking GBM (H12), leave-one-session-out on DEV. Compared with the DSP config it builds on,
evaluated on the same held-out sessions."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(LAB))
from experiments import sct_lab as X
from src.methods import candidate_ml as C
from src.methods import spectral_tracker as ST

pres = X.load_pre(10, X.DEV)
segs = {s.seg_id: s for s in X.segments()}
BASE = dict(rep="acf", bands=(2,), axes=("z",), w2=0.5, wh=0.3, emission="exp", beta=2.0, sig_rest=1.5,
            sig_move=3.0, mix=0.01, prior=(90, 30), cad_pen=0.3, cad_tol=0.06)

def ref_for(pre):
    s = segs[pre["seg_id"]]
    idx = np.clip(np.round((pre["t"] + X.lag() - s.t[0]) * 500).astype(int), 0, len(s.t) - 1)
    return s.polar[idx]

cands = {}
for pre in pres:
    d = C.candidates(pre, BASE, ref_for(pre))
    d["seg_id"], d["session"] = pre["seg_id"], pre["session"]
    cands[pre["seg_id"]] = d
allc = pd.concat(cands.values(), ignore_index=True)
print("candidates", len(allc), "positive rate", allc.label.mean().round(3),
      "windows with a correct candidate", allc.groupby(["seg_id", "w"]).label.max().mean().round(3))

out = {"ml": [], "dsp": []}
for sess in sorted({p["session"] for p in pres}):
    model = C.fit(allc[allc.session != sess])
    for pre in [p for p in pres if p["session"] == sess]:
        for name, (t, hr, conf) in (("ml", C.estimate(pre, model, BASE, cands[pre["seg_id"]].drop(columns=["label"]))),
                                    ("dsp", ST.estimate(pre, BASE))):
            out[name].append(pd.DataFrame(dict(seg_id=pre["seg_id"], rec_id=pre["rec_id"], session=sess, t=t, hr=hr, conf=conf)))
for name in out:
    est = pd.concat(out[name], ignore_index=True)
    df, rep = X.evaluate(est)
    X.log(f"loso_{name}", "E06 candidate GBM vs DSP (LOSO)", BASE, rep, dict(score=X.score(rep)), split="DEV-LOSO")
    print(f"{name:4s} score {X.score(rep):6.2f} | {X.short(rep)}")
    est.to_csv(LAB / f"results/tables/e06_{name}_estimates.csv", index=False)
