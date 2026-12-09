"""E04: combinations of the best one-factor changes from E03."""
import sys
from pathlib import Path
LAB = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(LAB))
from experiments import sct_lab as X

pres = X.load_pre(10, X.DEV)
B = dict(rep="acf", bands=(2,), axes=("z",), sensors=(0, 1, 2, 3), w2=0.25, emission="exp", beta=2.0,
         sig_rest=1.5, sig_move=3.0, mix=0.01, prior=(90, 30))
V = {
 "c_z_wide": B,
 "c_z_wide_w05": {**B, "w2": 0.5},
 "c_z_wide_wh03": {**B, "wh": 0.3},
 "c_z_wide_w05_wh03": {**B, "w2": 0.5, "wh": 0.3},
 "c_z_wide_w05_wh03_peak": {**B, "w2": 0.5, "wh": 0.3, "chan_weight": "peak"},
 "c_z_wide_w05_wh03_b3": {**B, "w2": 0.5, "wh": 0.3, "beta": 3.0},
 "c_z_wide_w05_wh03_b1": {**B, "w2": 0.5, "wh": 0.3, "beta": 1.0},
 "c_z_wide_w05_wh03_s2_4": {**B, "w2": 0.5, "wh": 0.3, "sig_rest": 2, "sig_move": 4},
 "c_z_wide_w05_wh03_mix03": {**B, "w2": 0.5, "wh": 0.3, "mix": 0.03},
 "c_z_wide_w05_wh03_prior110": {**B, "w2": 0.5, "wh": 0.3, "prior": (110, 40)},
 "c_zn_wide_w05_wh03": {**B, "w2": 0.5, "wh": 0.3, "axes": ("z", "n")},
 "c_z_wide_w05_wh03_b2030": {**B, "w2": 0.5, "wh": 0.3, "bands": (2, 3)},
}
for name, p in V.items():
    est = X.run(p, pres)
    df, rep = X.evaluate(est)
    X.log(name, "E04 combos", p, rep, dict(score=X.score(rep)))
    print(f"{name:28s} score {X.score(rep):6.2f} | {X.short(rep)}", flush=True)
