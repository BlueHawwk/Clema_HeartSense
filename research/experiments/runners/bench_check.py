"""Sanity: benchmark reproduces v4 (E19)."""
import sys, glob, pickle
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(LAB))
from src.bench import core as C
dfs = []
for p in sorted(glob.glob(str(LAB / "data/processed/bench/*.pkl"))):
    c = pickle.load(open(p, "rb"))
    F0, has, _ = C.channel_maps(c, ["rms_b20", "rms_b30"])
    F1, _, _ = C.channel_maps(c, ["mf"])
    mot, Ms = C.motion_feats(c)
    hr, conf, D = C.tail(0.7 * F0 + 0.3 * F1, has, mot, Ms)
    dfs.append(C.frame(c, np.where(has, hr, np.nan), conf, D))
print(pd.DataFrame([C.summary(pd.concat(dfs), "v4 (bench)")]).T)
