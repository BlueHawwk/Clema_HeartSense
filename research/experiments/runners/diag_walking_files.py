"""Which walking file is the problem? Per-recording errors (v1 nested LOSO, v3) + data-quality indicators:
dropouts, grid holes, clipping, motion level, cadence dominance, inter-sensor coherence, Polar behaviour, cardiac
visibility in rest pauses, gravity orientation of sensors (mounting)."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.signal import coherence
LAB = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(LAB))
from experiments import sct_lab as X
from src.evaluation import metrics as M

v1 = pd.read_csv(LAB / "results/tables/e08_nested_loso_estimates.csv")
v3 = pd.read_csv(LAB / "results/tables/e14_v3_estimates.csv")
vis = pd.read_csv(LAB / "results/exploration/visibility_windows.csv.gz")
prof = {Path(p["file"]).parent.name: p for p in json.load(open(LAB / "data/original_inventory/profile.json"))}
man = pd.read_csv(LAB / "data/original_inventory/recordings_manifest.csv").set_index("recording_id")
segs = X.segments()
rows = []
WALK = ("walking", "walk_fast")
for rec in ["R01", "R03", "R06", "R09", "R10"]:
    r = dict(rec=rec, file=man.loc[rec, "file_name"], date=man.loc[rec, "recording_date"])
    for name, d in (("v1", v1), ("v3", v3)):
        d = d[(d.rec_id == rec) & d.activity.isin(WALK)].dropna(subset=["ref"])
        if len(d):
            e = (d.hr - d.ref).abs()
            r[f"{name}_mae"], r[f"{name}_w5"], r[f"{name}_n"] = round(e.mean(), 1), round((e <= 5).mean(), 2), len(d)
    ss = [s for s in segs if s.rec_id == rec]
    acc = np.concatenate([s.acc for s in ss]); act = np.concatenate([s.activity for s in ss])
    w = np.isin(act, WALK)
    a = acc[w]
    r["walk_s"] = round(w.sum() / 500)
    for k, nm in enumerate(("c1", "c2", "dev", "back")):
        r[f"drop_{nm}%"] = round(100 * np.isnan(a[:, k]).any(axis=1).mean(), 1)
    r["clip_rows"] = int((np.abs(a) >= 19.5).any(axis=(1, 2)).sum())
    mag = np.linalg.norm(a, axis=2)
    r["motion_std_c1"] = round(float(np.nanstd(mag[:, 0])), 2)
    g = np.nanmedian(a, axis=0)  # gravity direction per sensor (mounting)
    r["c1_gravity_xyz"] = np.round(g[0], 1).tolist(); r["c2_gravity_xyz"] = np.round(g[1], 1).tolist()
    aa = np.nan_to_num(a[:150000])
    f, C = coherence(aa[:, 0, 2], aa[:, 1, 2], fs=500, nperseg=256)
    r["coh_c1z_c2z_20_80"] = round(float(C[(f >= 20) & (f <= 80)].mean()), 2)
    f, C = coherence(aa[:, 0, 2], aa[:, 3, 2], fs=500, nperseg=256)
    r["coh_c1z_back_20_80"] = round(float(C[(f >= 20) & (f <= 80)].mean()), 2)
    pol = np.concatenate([s.polar for s in ss])[w]
    r["polar_mean"], r["polar_std"] = round(np.nanmean(pol), 1), round(np.nanstd(pol), 1)
    vv = vis[(vis.rec_id == rec) & vis.activity.isin(WALK) & (vis.band == "20-60") & (vis.axis == "z")]
    r["vis_hit_20_60_z"] = round(vv.hit.mean(), 2); r["vis_snr_db"] = round(vv.snr_db.median(), 1)
    r["cadence_med"] = round(vv.cadence.median(), 1)
    r["hr_minus_cadence_med"] = round((vv.ref - vv.cadence).median(), 1)
    r["grid_holes"] = int(sum(s.meta["grid_holes"] for s in ss))
    rows.append(r)
D = pd.DataFrame(rows)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 50)
print(D.T.to_string())
D.to_csv(LAB / "results/tables/diag_walking_files.csv", index=False)
