"""E05: motion-gated cadence-harmonic penalty. Q: does excluding step/stride harmonics fix marching/fast walking
without breaking walking (where HR~cadence happens)?"""
import sys
from pathlib import Path
LAB = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(LAB))
from experiments import sct_lab as X

pres = X.load_pre(10, X.DEV)
B = dict(rep="acf", bands=(2,), axes=("z",), w2=0.25, emission="exp", beta=2.0, sig_rest=1.5, sig_move=3.0,
         mix=0.01, prior=(90, 30))
V = {}
for pen in (0.1, 0.2, 0.3, 0.5):
    for tol in (0.04, 0.06, 0.1):
        V[f"cad_p{pen}_t{tol}"] = {**B, "cad_pen": pen, "cad_tol": tol}
V["cad_p0.3_t0.06_mult4"] = {**B, "cad_pen": 0.3, "cad_tol": 0.06, "cad_mult": (0.5, 1.0, 1.5, 2.0)}
V["cad_p0.3_t0.06_mot0.6"] = {**B, "cad_pen": 0.3, "cad_tol": 0.06, "cad_mot": 0.6}
V["cad_p0.3_t0.06_w05wh03"] = {**B, "cad_pen": 0.3, "cad_tol": 0.06, "w2": 0.5, "wh": 0.3}
for name, p in V.items():
    est = X.run(p, pres)
    df, rep = X.evaluate(est)
    X.log(name, "E05 cadence penalty", p, rep, dict(score=X.score(rep)))
    print(f"{name:26s} score {X.score(rep):6.2f} | {X.short(rep)}", flush=True)
