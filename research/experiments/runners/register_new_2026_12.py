"""Register the 6 recordings of 2026-12-04 (new hardware: +-4 g, device moved between chest1 and chest2 on the body,
back sensor working) as R11-R16, session S09. Appends to the inventory manifests (idempotent). Raw copies live in
data/raw/<name>/<name>.csv; the original zips (../data/recordings) are untouched."""
import hashlib, json, sys, zipfile
from datetime import datetime, timezone
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[2]
SRC = LAB.parent / "data" / "recordings"
NEW = [("R11", "newDiffMovStabilization", "mixed"), ("R12", "newDiffMovWithoutStab", "mixed"),
       ("R13", "newWalkHighBpmFastWalkEndStab", "mixed"), ("R14", "newSittingStab", "sitting"),
       ("R15", "newStandingStab", "standing"), ("R16", "newLastMovFasterStab", "mixed")]
man_p = LAB / "data/original_inventory/recordings_manifest.csv"; chk_p = LAB / "data/original_inventory/file_checksums.csv"
man = pd.read_csv(man_p); chk = pd.read_csv(chk_p)
for rid, name, act in NEW:
    if rid in set(man.recording_id):
        continue
    csv = LAB / f"data/raw/{name}/{name}.csv"; zp = SRC / f"{name}.zip"
    b = csv.read_bytes(); sha = hashlib.sha256(b).hexdigest()
    d = pd.read_csv(csv, low_memory=False)
    A = d[["c1x","c1y","c1z","c2x","c2y","c2z","dx","dy","dz","bx","by","bz"]].to_numpy(float).reshape(-1, 4, 3)
    z = (A == 0).all(2).mean(0); dur = (d.t_us.iloc[-1] - d.t_us.iloc[0]) / 1e6
    pol = pd.to_numeric(d.polar_bpm, errors="coerce")
    sat = [(np.abs(A[:, k]) > 39.0).any(1).sum() for k in range(4)]
    ts = datetime.fromtimestamp(float(d.pc_time.iloc[0]), timezone.utc)
    man.loc[len(man)] = dict(recording_id=rid, original_path=f"{name}.zip!/{name}.csv", canonical_path=f"data/raw/{name}/{name}.csv",
        file_name=f"{name}.csv", format="csv", schema="|".join(d.columns), size_bytes=len(b), sha256=sha, sensor_count=4,
        sensors_with_data="chest1;chest2;device;back", channels=12, gyro="no", sampling_rate=500,
        effective_rows_per_s=round(len(d) / dur, 2), duration_seconds=round(dur, 1), wallclock_span_s=round(float(d.pc_time.iloc[-1] - d.pc_time.iloc[0]), 1),
        activity=act, labels_seconds=json.dumps({"none": round(dur, 1)}), session_id="S09", recording_date=ts.date().isoformat(),
        pc_time_start_utc=ts.isoformat(timespec="seconds"), participant_id=np.nan, reference_hr_available="polar_bpm",
        reference_path=f"data/raw/{name}/{name}.csv#polar_bpm", polar_range=f"{pol.min():.0f}-{pol.max():.0f}",
        data_quality_notes=("NEW HARDWARE 2026-12-04: +-4 g (values >19.6 present), device between chest1 and chest2 on the body, "
                            f"back working; zero fraction {np.round(z, 4).tolist()}; rows >39 m/s2 per sensor {sat}"),
        metadata_confidence="medium: activity from file name; mixed files labelled by motion (data/metadata/activity_new.csv)")
    zi = zipfile.ZipFile(zp).getinfo(f"{name}.csv")
    chk.loc[len(chk)] = dict(path=f"{name}.zip", kind="original", size_bytes=zp.stat().st_size,
                             sha256=hashlib.sha256(zp.read_bytes()).hexdigest(), source_archive="", zip_crc32="", zip_mtime="")
    chk.loc[len(chk)] = dict(path=f"data/raw/{name}/{name}.csv", kind="extracted_copy", size_bytes=len(b), sha256=sha,
                             source_archive=f"{name}.zip", zip_crc32=format(zi.CRC, "08x"), zip_mtime=datetime(*zi.date_time).isoformat())
    print(rid, name, round(dur), "s", ts)
man.to_csv(man_p, index=False); chk.to_csv(chk_p, index=False)
