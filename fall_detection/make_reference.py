"""
make_reference.py - public-data reference for analyze_recording.py: quantiles of the 7 stage-2 features per group.
Usage: python make_reference.py windows_1p9.npz --exclude D13,D14        -> reference_features.json
"""
import argparse
import json

import numpy as np

import stage2_features as SF

ap = argparse.ArgumentParser()
ap.add_argument("npz")
ap.add_argument("--exclude", default="D13,D14")
a = ap.parse_args()
d = np.load(a.npz)
exc = [t for t in a.exclude.split(",") if t]
keep = (d["y"] >= 0) & ~np.isin(d["task"], exc)
X, y, src = d["X"][keep], d["y"][keep], d["source"][keep]
F = SF.features(X)
Q = [5, 25, 50, 75, 95]
groups = {"SisFall waist, non-fall": (src == "sisfall") & (y == 0), "MHEALTH chest, non-fall": (src == "mhealth") & (y == 0),
          "SisFall waist, falls": (src == "sisfall") & (y == 1), "simulation, falls": (src == "sim") & (y == 1)}
ref = {"features": SF.NAMES, "quantiles": Q, "stage1_threshold_g": float(d["thr"]), "groups": {}}
for g, m in groups.items():
    ref["groups"][g] = {"n": int(m.sum()), "q": np.percentile(F[m], Q, axis=0).T.round(4).tolist()}
json.dump(ref, open("reference_features.json", "w"), indent=1)
print({g: v["n"] for g, v in ref["groups"].items()})
