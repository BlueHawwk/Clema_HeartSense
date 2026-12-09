"""E22: which accelerometers to use. Sensors: 0 chest-1, 1 chest-2, 2 device, 3 back.
(a) HR-evidence subsets (all 15 non-empty subsets) for the v4 core (z RMS 20-60/30-80 ACF, no matched filter) and
    for v4 / A27 (matched filter + filterbank restricted to the subset where possible);
(b) motion-reference subsets (which sensors define motion level and cadence): all, chests, device, back, device+back.
Same tail, all 10 files; per-activity MAE + reliable-mode summary."""
import glob, itertools, pickle, sys
from pathlib import Path
import numpy as np, pandas as pd
from joblib import Parallel, delayed
LAB = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(LAB))
from src.bench import core as C, algos as A

PATHS = sorted(glob.glob(str(LAB / "data/processed/bench/*.pkl")))
NAMES = {0: "c1", 1: "c2", 2: "dev", 3: "back"}
SUBSETS = [s for r in range(1, 5) for s in itertools.combinations(range(4), r)]

def sub(c, key, sens):
    X = c[key]
    if key == "fb":
        cols = [b * 3 + s for b in range(8) for s in sens if s < 3]
    else:
        cols = list(sens)
    return X[:, cols] if cols else None

def maps(c, sens, keys, win=C.W):
    X = [sub(c, k, sens) for k in keys]
    X = [x for x in X if x is not None]
    if not X:
        return None
    cc = dict(c); cc["_x"] = np.concatenate(X, axis=1)
    return C.channel_maps(cc, ["_x"])

def motion(c, sens):
    cc = dict(c); cc["low"] = c["low"][:, list(sens)]
    return C.motion_feats(cc)

def run_seg(path):
    c = pickle.load(open(path, "rb"))
    out = []
    mot_all = C.motion_feats(c)
    F1, _, _ = C.channel_maps(c, ["mf"])
    for sens in SUBSETS:
        r = maps(c, sens, ["rms_b20", "rms_b30"])
        F0, has, per = r
        # v4 core (no matched filter)
        hr, conf, D = C.tail(F0, has, *mot_all)
        out.append(("core", sens, "all", C.frame(c, np.where(has, hr, np.nan), conf, D)))
        # v4 with matched filter only if subset contains a chest/device sensor
        mfuse = any(s < 3 for s in sens)
        F = 0.7 * F0 + 0.3 * F1 if mfuse else F0
        hr, conf, D = C.tail(F, has, *mot_all)
        out.append(("v4", sens, "all", C.frame(c, np.where(has, hr, np.nan), conf, D)))
        # A27 = mean(autogram(fb subset) , pica(rms subset + mf))
        fb = maps(c, sens, ["fb"])
        if fb is not None and mfuse:
            ctx = {"mot": mot_all}
            cc = dict(c); cc["fb"] = sub(c, "fb", sens); cc["rms_b20"] = sub(c, "rms_b20", sens); cc["rms_b30"] = sub(c, "rms_b30", sens)
            Fa, ha = A.fb_autogram(cc, ctx); Fp, hp = A.pica(cc, ctx)
            hr, conf, D = C.tail(0.5 * (Fa + Fp), ha, *mot_all)
            out.append(("A27", sens, "all", C.frame(c, np.where(ha, hr, np.nan), conf, D)))
    # motion reference subsets with full v4 evidence
    F0, has, _ = C.channel_maps(c, ["rms_b20", "rms_b30"])
    for ms in [(0, 1), (2,), (3,), (2, 3), (0, 1, 2)]:
        hr, conf, D = C.tail(0.7 * F0 + 0.3 * F1, has, *motion(c, ms))
        out.append(("v4_motionref", (0, 1, 2, 3), "+".join(NAMES[s] for s in ms), C.frame(c, np.where(has, hr, np.nan), conf, D)))
    return out

res = Parallel(n_jobs=7)(delayed(run_seg)(p) for p in PATHS)
groups = {}
for r in res:
    for fam, sens, mref, df in r:
        groups.setdefault((fam, sens, mref), []).append(df)
rows = []
for (fam, sens, mref), dfs in groups.items():
    df = pd.concat(dfs, ignore_index=True)
    s = C.summary(df, fam)
    s.update(sensors="+".join(NAMES[x] for x in sens), motion_ref=mref, n_sens=len(sens))
    d = df.dropna(subset=["ref"]); d = d[d.rec_id.isin(C.DEV)]
    rel = (d.D.fillna(0) <= 0.6) & (d.conf >= 0.3)
    s["reliable_MAE"] = round((d.hr - d.ref).abs()[rel].mean(), 2); s["reliable_cov"] = round(rel.mean(), 3)
    s["wrong_rel_%"] = round(100 * (((d.hr - d.ref).abs() > 10) & rel).mean(), 2)
    rows.append(s)
T = pd.DataFrame(rows)
T.to_csv(LAB / "results/tables/sensor_study.csv", index=False)
pd.set_option("display.width", 260)
cols = ["algo", "sensors", "motion_ref", "score2", "sitting", "standing", "walking", "marching", "walk_fast", "TEST_R05", "TEST_R10", "reliable_MAE", "reliable_cov", "wrong_rel_%"]
for fam in ("core", "v4", "A27"):
    print(T[T.algo == fam].sort_values("score2")[cols].head(15).to_string(index=False)); print()
print(T[T.algo == "v4_motionref"][cols].to_string(index=False))
