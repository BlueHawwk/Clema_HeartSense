"""E02: one-factor ablations around SCT default (DEV, lag fixed by protocol)."""
import sys
from pathlib import Path
LAB = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(LAB))
from experiments import sct_lab as X

pres = X.load_pre(10, X.DEV)
V = {
 "default": {},
 "no_harm": dict(h2=0, h_sub=0),
 "h2_only": dict(h_sub=0),
 "hsub_only": dict(h2=0),
 "fusion_mean": dict(fusion="mean"),
 "fusion_geo": dict(fusion="geo"),
 "band_10_30": dict(bands=(1,)), "band_20_60": dict(bands=(2,)), "band_5_15": dict(bands=(0,)),
 "band_30_80": dict(bands=(3,)), "bands_all": dict(bands=(0,1,2,3,4)), "bands_5_60": dict(bands=(0,1,2)),
 "axes_all": dict(axes=("x","y","z","n")), "axes_z": dict(axes=("z",)), "axes_n": dict(axes=("n",)),
 "sens_chests": dict(sensors=(0,1)), "sens_no_back": dict(sensors=(0,1,2)),
 "beta2": dict(beta=2.0), "beta4": dict(beta=4.0), "beta05": dict(beta=0.5),
 "sig_small": dict(sig_rest=0.7, sig_move=1.5), "sig_big": dict(sig_rest=3, sig_move=6),
 "mix0": dict(mix=0.001), "mix05": dict(mix=0.05),
 "alpha05": dict(alpha=0.5), "alpha09": dict(alpha=0.9), "alpha1": dict(alpha=1.0, mot_ref=0.2),
 "fixedlag5": dict(mode="fixedlag", lag=5), "viterbi": dict(mode="viterbi"),
}
import json
for name, p in V.items():
    est = X.run(p, pres)
    df, rep = X.evaluate(est)
    X.log(name, "E02 ablation", p, rep, dict(score=X.score(rep)))
    print(f"{name:13s} score {X.score(rep):6.2f} | {X.short(rep)}", flush=True)
