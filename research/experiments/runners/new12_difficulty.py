"""E42: is the R11-R16 improvement hardware or easier conditions? Compare old (R01-R10) and new (R11-R16) moving windows
at matched difficulty: motion level and distance of true HR from the nearest cadence harmonic (0.5x,1x,2x)."""
import glob, pickle, sys
from pathlib import Path
import numpy as np, pandas as pd
from joblib import Parallel, delayed
LAB = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(LAB))
from src.bench import core as C


def feats(p):
    c = pickle.load(open(p, "rb")); cm = dict(c); cm["low"] = c["low"][:, :3]
    mot, Ms = C.motion_feats(cm)
    return pd.DataFrame(dict(seg_id=c["seg_id"], t=C.win_times(c), mot=mot, cad=C.G[Ms.argmax(1)]))


F = pd.concat(Parallel(n_jobs=6)(delayed(feats)(p) for p in sorted(glob.glob(str(LAB / "data/processed/bench/*.pkl")))))
old = pd.read_csv(LAB / "results/tables/final_v6_rerun.csv"); new = pd.read_csv(LAB / "results/tables/new_2026_12/E40_v6.csv")
d = pd.concat([old.assign(hw="old"), new.assign(hw="new")]).dropna(subset=["ref"])
d["t"] = d.t.round(3); F["t"] = F.t.round(3)
d = d.merge(F, on=["seg_id", "t"]); d["e"] = (d.hr - d.ref).abs()
m = d[d.mot > 0.3].copy()
m["dist"] = np.min([np.abs(m.ref - k * m.cad) / m.ref for k in (0.5, 1, 2)], axis=0)
m["dbin"] = pd.cut(m.dist, [0, .05, .1, .2, .3, 1]); m["mbin"] = pd.cut(m.mot, [.3, .6, 1, 1.5, 2.5, 10])
pd.set_option("display.width", 200)
print("moving windows:", m.groupby("hw").size().to_dict())
print("motion level median:", m.groupby("hw").mot.median().round(2).to_dict(), " cadence median:", m.groupby("hw").cad.median().to_dict(),
      " HR median:", m.groupby("hw").ref.median().to_dict())
print("\nshare of windows by HR-cadence distance"); print(m.groupby(["hw", "dbin"], observed=True).size().unstack(0).pipe(lambda x: (x / x.sum()).round(2)).to_string())
print("\nMAE by HR-cadence distance"); print(m.groupby(["dbin", "hw"], observed=True).e.mean().unstack().round(2).to_string())
print("\nMAE by motion level"); print(m.groupby(["mbin", "hw"], observed=True).e.agg(["mean", "size"]).unstack().round(2).to_string())
print("\nMAE by distance x motion (mot<=1.5)"); s = m[m.mot <= 1.5]; print(s.groupby(["dbin", "hw"], observed=True).e.agg(["mean", "size"]).unstack().round(2).to_string())
