"""E03: ACF (periodicity) representation inside the SCT framework. Q: does legacy-style ACF + new fusion/tracker
beat legacy? which bands/channels/tracker help?"""
import sys
from pathlib import Path
LAB = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(LAB))
from experiments import sct_lab as X

pres = X.load_pre(10, X.DEV)
LEG = dict(rep="acf", bands=(2,), axes=("x", "y", "z"), sensors=(0, 1, 2, 3), w2=0.25, emission="exp", beta=2.0,
           sig_rest=1.0, sig_move=1.0, mix=0.002, prior=(80, 25))
V = {
 "acf_legacylike": LEG,
 "acf_leg_wide": {**LEG, "sig_rest": 1.5, "sig_move": 3.0, "mix": 0.01, "prior": (90, 30)},
 "acf_beta4": {**LEG, "beta": 4.0},
 "acf_beta8": {**LEG, "beta": 8.0},
 "acf_band10_30": {**LEG, "bands": (1,)},
 "acf_band10_60": {**LEG, "bands": (1, 2)},
 "acf_band5_60": {**LEG, "bands": (0, 1, 2)},
 "acf_band20_80": {**LEG, "bands": (2, 3)},
 "acf_axes_zn": {**LEG, "axes": ("z", "n")},
 "acf_axes_z": {**LEG, "axes": ("z",)},
 "acf_axes_all": {**LEG, "axes": ("x", "y", "z", "n")},
 "acf_chests": {**LEG, "sensors": (0, 1)},
 "acf_peakw": {**LEG, "chan_weight": "peak"},
 "acf_w2_0": {**LEG, "w2": 0.0},
 "acf_w2_05": {**LEG, "w2": 0.5},
 "acf_wh03": {**LEG, "wh": 0.3},
 "acf_alpha03": {**LEG, "alpha": 0.3},
 "acf_viterbi": {**LEG, "mode": "viterbi"},
 "acf_fixlag5": {**LEG, "mode": "fixedlag", "lag": 5},
}
for name, p in V.items():
    est = X.run(p, pres)
    df, rep = X.evaluate(est)
    X.log(name, "E03 acf representation", p, rep, dict(score=X.score(rep)))
    print(f"{name:15s} score {X.score(rep):6.2f} | {X.short(rep)}", flush=True)
