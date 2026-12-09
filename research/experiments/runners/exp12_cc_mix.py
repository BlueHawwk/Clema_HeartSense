"""E12: mix cross-sensor-cancelled ACF (H19, causal block fit) into the z-channel evidence in moving windows only,
on top of the E11 best dominance-gated prior. Q: does stronger SCG evidence in motion help marching/fast walking?"""
import copy, json, pickle, sys
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(LAB))
from experiments import sct_lab as X
from src.methods import spectral_tracker as ST
from src.methods import physio_prior as PP
from src.evaluation import metrics as M

V1 = json.loads((LAB / "experiments/configs/final_sct.json").read_text())["params"]
V1 = {k: tuple(v) if isinstance(v, list) else v for k, v in V1.items()}
pres = X.load_pre(10, X.DEV)
segs = {s.seg_id: s for s in X.segments()}
CC = {p["seg_id"]: pickle.load(open(LAB / f"data/processed/windows/{p['seg_id']}_w10_cc.pkl", "rb")) for p in pres}
ZCH = [s * 4 + 2 for s in range(4)]

def mixed(pre, lam, mot_thr=0.3):
    q = dict(pre); cc = CC[pre["seg_id"]]
    mv = pre["motion"] > mot_thr
    for key, kx in (("A1", "A1x"), ("A2", "A2x"), ("AH", "AHx")):
        A = pre[key].copy()
        for j, b in enumerate((2, 3)):
            raw = A[:, b][:, ZCH]
            x = cc[kx][:, j]
            both = np.where(np.isnan(x), raw, (1 - lam) * raw + lam * x)
            A[mv, b][:, ZCH] = 0  # placeholder (numpy fancy indexing copy) - real assignment below
            sub = A[:, b].copy(); sub[:, ZCH] = np.where(mv[:, None, None], both, raw); A[:, b] = sub
        q[key] = A
    return q

def ref(pre):
    s = segs[pre["seg_id"]]
    i = np.clip(np.round((pre["t"] + X.lag() - s.t[0]) * 500).astype(int), 0, len(s.t) - 1)
    return s.polar[i]
REFS = {p["seg_id"]: ref(p) for p in pres}
cache = {}
def model_excl(u):
    if u not in cache:
        tr = [p for p in pres if p["session"] != u]
        cache[u] = PP.fit(tr, [REFS[p["seg_id"]] for p in tr])
    return cache[u]

rows = []
for lam in (0.0, 0.3, 0.5, 0.7, 1.0):
    for prior in (False, True):
        est = []
        for p in pres:
            pm = mixed(p, lam) if lam else p
            prm = {**V1, "beta_move": 0.5}
            L = None
            if prior:
                hss = model_excl(p["session"]).predict(PP.features(p)[PP.FEATS])
                L = np.exp(-0.5 * ((ST.GRID[None, :] - hss[:, None]) / 25.0) ** 2) + 0.05
                L[PP.cadence_dominance(pm, V1) <= 0.7] = 1.0
            t, hr, conf = ST.estimate(pm, prm, L)
            est.append(pd.DataFrame(dict(seg_id=p["seg_id"], rec_id=p["rec_id"], session=p["session"], t=t, hr=hr, conf=conf)))
        rep = M.report(M.attach_reference(pd.concat(est, ignore_index=True), X.segments(), X.lag()), ("activity",))
        X.log(f"cc_mix{lam}_prior{int(prior)}", "E12 cross-sensor cancellation mix in motion", dict(lam=lam, prior=prior), rep,
              dict(score2=X.score2(rep)))
        print(f"lam {lam} prior {prior}: score2 {X.score2(rep):.2f} | {X.short(rep)}", flush=True)
