"""Builds checksums + recordings/reference/segment manifests from profile.json and the original repo (read-only).

Usage: py -I scripts/build_manifest.py <lab_root> <original_repo_root>
"""
import csv
import datetime as dt
import hashlib
import json
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

# Curated metadata from the audit (source of each value is given in metadata_source). Order = chronological.
META = {
    "walking_realtime_with_polar": dict(id="R01", date="2026-11-17", activity="walking", session="S01",
        notes="8 rows with two merged t_us values (lost newline) -> use 'sec' or repair; label=walking for 955 s",
        conf="medium: activity from label column + file name; date from zip entry mtime"),
    "moving_with-polar_higher_bpm": dict(id="R02", date="2026-11-24", activity="marching", session="S02",
        notes="114.6 s hole in t_us at one point (two contiguous parts); last row truncated (NaN); label=marching 689 s",
        conf="medium: label column; 'moving' in name is generic"),
    "walking+marching_with_polar": dict(id="R03", date="2026-11-26", activity="walking;marching", session="S03",
        notes="ONLY file with gyroscope columns (different firmware than repo .ino); 3470 rows with dt=4 ms (lost rows)",
        conf="high: label column has walking/marching segments"),
    "marching_low_filters": dict(id="R04", date="2026-11-27", activity="marching", session="S04",
        notes="zip also contains marching_low_filters.png (legacy live_scg_3 vs live_scg_4 comparison); labels all 'none'",
        conf="low-medium: activity only from file name"),
    "barkin_high_bpm_with_polar_and_filter": dict(id="R05", date="2026-12-01", activity="unknown(high_bpm)", session="S05",
        notes="contains filter_hr_scg3/filter_hr_scg4 legacy outputs; HR 123-167; meaning of 'barkin' unknown; labels 'none'",
        conf="low: activity unknown"),
    "fast_walking_high_bpm": dict(id="R06", date="2026-12-03", activity="walk_fast;marching;stand_sit", session="S06",
        notes="two sub-recordings in 'recording' column (FAST-WALKING_HIGH-BPM 281 s, FAST-WALKING 422 s) separated by 89.8 s hole; labels none/marching/stand_sit",
        conf="medium: name + recording/label columns; 'none' part assumed fast walking (unverified)"),
    "sitting": dict(id="R07", date="2026-12-03", activity="sitting", session="S07",
        notes="same ESP boot + contiguous pc_time as R08,R09; Polar valid from 64 s; back sensor dropouts (longest 13 s)",
        conf="medium: activity from file name only (labels 'none')"),
    "standing": dict(id="R08", date="2026-12-03", activity="standing", session="S07",
        notes="back sensor missing 89% of time; chest-1 zero run 7.7 s; Polar valid from 20 s",
        conf="medium: activity from file name only"),
    "walking_diff_her_stabilization": dict(id="R09", date="2026-12-03", activity="walking", session="S07",
        notes="back sensor absent (all zero); 2.4 s simultaneous dropout of all sensors; meaning of 'diff_her_stabilization' unknown (different harness/strap?)",
        conf="medium: activity from file name only"),
    "walkingBetterStablDiffHear": dict(id="R10", date="2026-12-03", activity="walking", session="S08",
        notes="back sensor absent; t_us has +704 us offset (different boot); 'BetterStabl' suggests different mounting - unverified",
        conf="medium: activity from file name only"),
}


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def segments(csv_path, rec_id):
    """contiguous segments: split at holes > 1 s in time (sec col if t_us is corrupt) and at 'recording' changes"""
    cols = pd.read_csv(csv_path, nrows=0).columns
    use = [c for c in ("t_us", "sec", "recording") if c in cols]
    d = pd.read_csv(csv_path, usecols=use, low_memory=False)
    if rec_id == "R01":
        t = d["sec"].to_numpy(float)
    else:
        t = d["t_us"].to_numpy(float) / 1e6
    cut = np.flatnonzero(np.abs(np.diff(t)) > 1.0) + 1
    if "recording" in d:
        r = d["recording"].astype(str).to_numpy()
        cut = np.union1d(cut, np.flatnonzero(r[1:] != r[:-1]) + 1)
    bounds = [0, *cut.tolist(), len(d)]
    out = []
    for k, (a, b) in enumerate(zip(bounds[:-1], bounds[1:])):
        out.append(dict(segment_id=f"{rec_id}_s{k + 1}", recording_id=rec_id, row_start=a, row_end=b,
                        duration_s=round((b - a) / 500, 1),
                        sub_recording=str(d["recording"].iloc[a]) if "recording" in d else ""))
    return out


def main(lab, orig):
    lab, orig = Path(lab), Path(orig)
    prof = {Path(p["file"]).parent.name: p for p in json.loads((lab / "data/original_inventory/profile.json").read_text())}
    inv = lab / "data/original_inventory"

    # checksums: every original repo file (excluding the lab itself) + every extracted csv/png
    rows = []
    for p in sorted(orig.iterdir()):
        if p.is_file():
            rows.append(dict(path=p.name, kind="original", size_bytes=p.stat().st_size, sha256=sha256(p), source_archive=""))
            if p.suffix == ".zip":
                with zipfile.ZipFile(p) as z:
                    for zi in z.infolist():
                        ex = lab / "data/raw" / p.stem / zi.filename
                        rows.append(dict(path=str(ex.relative_to(lab)).replace("\\", "/"), kind="extracted_copy",
                                         size_bytes=ex.stat().st_size, sha256=sha256(ex), source_archive=p.name,
                                         zip_crc32=f"{zi.CRC:08x}", zip_mtime=dt.datetime(*zi.date_time).isoformat()))
    fields = ["path", "kind", "size_bytes", "sha256", "source_archive", "zip_crc32", "zip_mtime"]
    with open(inv / "file_checksums.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fields); w.writeheader(); w.writerows(rows)
    shas = [r["sha256"] for r in rows if r["kind"] == "extracted_copy"]
    dup = len(shas) - len(set(shas))

    rec, ref, segs = [], [], []
    for stem, m in sorted(META.items(), key=lambda kv: kv[1]["id"]):
        p = prof[stem]
        csvp = lab / p["file"]
        sens = p["sensors"]
        alive = [k for k, v in sens.items() if v["all_zero_frac"] < 0.5]
        zero_note = "; ".join(f"{k} zero {100 * v['all_zero_frac']:.1f}% (max run {v['longest_zero_run_s']} s)"
                              for k, v in sens.items() if v["all_zero_rows"] > 10)
        clip_note = "; ".join(f"{k} clipped rows {v['clipped_rows']}" for k, v in sens.items() if v["clipped_rows"])
        pc = ""
        if "pc_time_span_s" in p:
            first_pc = pd.read_csv(csvp, usecols=["pc_time"], nrows=1)["pc_time"].iloc[0]
            pc = dt.datetime.fromtimestamp(first_pc, dt.timezone.utc).isoformat(timespec="seconds")
        dur_valid = p["rows"] / 500.0  # recorded rows at 500 rows/s (excludes holes)
        rec.append(dict(
            recording_id=m["id"], original_path=f"{stem}.zip!/{csvp.name}",
            canonical_path=str(csvp.relative_to(lab)).replace("\\", "/"), file_name=csvp.name, format="csv",
            schema="|".join(p["columns"]), size_bytes=p["size_bytes"], sha256=p["sha256"],
            sensor_count=4, sensors_with_data=";".join(alive), channels=12 + len(p["gyro_columns"]),
            gyro="yes" if p["gyro_columns"] else "no", sampling_rate=500,
            effective_rows_per_s=round(p["effective_fs_hz"], 2), duration_seconds=round(dur_valid, 1),
            wallclock_span_s=round(p["duration_s_from_t_us"], 1) if m["id"] != "R01" else 1210.2,
            activity=m["activity"], labels_seconds=json.dumps(p.get("labels_seconds", {})),
            session_id=m["session"], recording_date=m["date"], pc_time_start_utc=pc,
            participant_id="", reference_hr_available="polar_bpm",
            reference_path=f"{str(csvp.relative_to(lab))}#polar_bpm".replace("\\", "/"),
            polar_range=f"{p['polar_min']:.0f}-{p['polar_max']:.0f}",
            data_quality_notes="; ".join(x for x in (m["notes"], zero_note, clip_note) if x),
            metadata_confidence=m["conf"]))
        ref.append(dict(
            recording_id=m["id"], source="column polar_bpm (Polar H10, written by recorder)",
            kind="continuous, sample-and-hold", update_interval_s_median=p["polar_change_interval_s"]["median"],
            update_interval_s_p90=p["polar_change_interval_s"]["p90"], resolution="integer bpm",
            nonnull_frac=round(p["polar_nonnull_frac"], 4), first_valid_s=p["polar_first_valid_s"],
            min_bpm=p["polar_min"], max_bpm=p["polar_max"], mean_bpm=round(p["polar_mean"], 1),
            raw_or_smoothed="device-averaged HR (Polar internal smoothing; RR intervals NOT recorded)",
            sync="host-side: value attached to sensor row on arrival; BLE + host latency unknown",
            other_reference_columns=";".join(c for c in p["columns"] if c.startswith("filter_hr")),
            notes="lag vs. true HR to be estimated (cross-correlation with estimator); duplicated values = hold, not new beats"))
        segs += segments(csvp, m["id"])

    for name, data in (("recordings_manifest.csv", rec), ("reference_manifest.csv", ref)):
        with open(inv / name, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, list(data[0])); w.writeheader(); w.writerows(data)
    md = lab / "data/metadata"; md.mkdir(parents=True, exist_ok=True)
    with open(md / "segments.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, list(segs[0])); w.writeheader(); w.writerows(segs)
    print("checksums", len(rows), "duplicate extracted files", dup, "recordings", len(rec), "segments", len(segs))
    for r in rec:
        print(r["recording_id"], r["file_name"], r["duration_seconds"], r["pc_time_start_utc"], r["sensors_with_data"])
    for s in segs:
        print(s)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
