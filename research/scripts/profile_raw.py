"""Stage-0 profiler: read every raw CSV (read-only), compute format/quality/reference statistics.

Usage: py -I scripts/profile_raw.py <lab_root>
Writes <lab_root>/data/original_inventory/profile.json
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ACC = ["c1x", "c1y", "c1z", "c2x", "c2y", "c2z", "dx", "dy", "dz", "bx", "by", "bz"]
SENS = {"chest1": ACC[0:3], "chest2": ACC[3:6], "device": ACC[6:9], "back": ACC[9:12]}
CLIP = 19.5  # +-2 g = 19.6 m/s^2


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def runs(mask):
    """lengths of consecutive True runs"""
    m = np.concatenate([[0], mask.astype(np.int8), [0]])
    d = np.diff(m)
    return np.flatnonzero(d == -1) - np.flatnonzero(d == 1)


def profile(path):
    d = pd.read_csv(path, low_memory=False)
    r = {"file": str(path), "size_bytes": path.stat().st_size, "sha256": sha256(path),
         "columns": list(d.columns), "rows": int(len(d))}
    t = pd.to_numeric(d["t_us"], errors="coerce").to_numpy()
    dt = np.diff(t) / 1e3  # ms
    r["t_us_first"], r["t_us_last"] = float(np.nanmin(t)), float(np.nanmax(t))
    r["duration_s_from_t_us"] = float((t[-1] - t[0]) / 1e6)
    vals, cnts = np.unique(np.round(dt, 3), return_counts=True)
    top = np.argsort(-cnts)[:6]
    r["dt_ms_top"] = {str(vals[i]): int(cnts[i]) for i in top}
    r["n_nonmonotonic"] = int(np.sum(dt <= 0))
    r["gaps_gt_10ms"] = int(np.sum(dt > 10))
    r["gap_total_s"] = float(np.sum(dt[dt > 10]) / 1e3)
    r["largest_gap_s"] = float(np.max(dt) / 1e3) if len(dt) else 0.0
    r["effective_fs_hz"] = float((len(t) - 1) / ((t[-1] - t[0]) / 1e6))
    if "pc_time" in d:
        pc = pd.to_numeric(d["pc_time"], errors="coerce").to_numpy()
        r["pc_time_span_s"] = float(np.nanmax(pc) - np.nanmin(pc))
        r["pc_minus_esp_drift_s"] = float((pc[-1] - pc[0]) - (t[-1] - t[0]) / 1e6)
    # sensors
    sens = {}
    for name, cols in SENS.items():
        X = d[cols].apply(pd.to_numeric, errors="coerce").to_numpy()
        nan = np.isnan(X).any(axis=1)
        zero = (X == 0).all(axis=1)
        zr = runs(zero)
        clip = (np.abs(X) >= CLIP).any(axis=1)
        Xv = X[~zero & ~nan]
        sens[name] = {
            "nan_rows": int(nan.sum()),
            "all_zero_rows": int(zero.sum()),
            "all_zero_frac": float(zero.mean()),
            "zero_runs": int(len(zr)),
            "longest_zero_run_s": float(zr.max() / 500) if len(zr) else 0.0,
            "clipped_rows": int(clip.sum()),
            "mean_norm_ms2": float(np.linalg.norm(Xv, axis=1).mean()) if len(Xv) else None,
            "std_per_axis": [float(s) for s in Xv.std(axis=0)] if len(Xv) else None,
        }
    r["sensors"] = sens
    gyro = [c for c in d.columns if c.endswith(("gx", "gy", "gz"))]
    r["gyro_columns"] = gyro
    # labels
    if "label" in d:
        lab = d["label"].astype(str)
        r["labels_seconds"] = {k: round(v / 500, 1) for k, v in lab.value_counts().items()}
        seg = (lab != lab.shift()).cumsum()
        segs = d.assign(_s=seg).groupby("_s").agg(label=("label", "first"), n=("label", "size"))
        r["label_segments"] = [(str(a), round(b / 500, 1)) for a, b in zip(segs["label"], segs["n"])]
    if "recording" in d:
        r["recording_values"] = {k: int(v) for k, v in d["recording"].astype(str).value_counts().items()}
    # reference
    if "polar_bpm" in d:
        p = pd.to_numeric(d["polar_bpm"], errors="coerce").to_numpy()
        ok = ~np.isnan(p)
        r["polar_nonnull_frac"] = float(ok.mean())
        r["polar_first_valid_s"] = float(np.argmax(ok) / 500) if ok.any() else None
        if ok.any():
            pv = p[ok]
            r["polar_min"], r["polar_max"], r["polar_mean"] = float(pv.min()), float(pv.max()), float(pv.mean())
            r["polar_is_integer"] = bool(np.all(np.abs(pv - np.round(pv)) < 1e-9))
            ch = np.flatnonzero(np.diff(p) != 0)  # includes nan transitions
            ch = ch[ok[ch] & ok[ch + 1]]
            r["polar_value_changes"] = int(len(ch))
            if len(ch) > 2:
                iv = np.diff(ch) / 500
                r["polar_change_interval_s"] = {"median": float(np.median(iv)), "p10": float(np.percentile(iv, 10)),
                                                "p90": float(np.percentile(iv, 90)), "max": float(iv.max())}
                r["polar_abs_step_bpm_median"] = float(np.median(np.abs(np.diff(p)[ch])))
    for c in d.columns:
        if c.startswith("filter_hr"):
            v = pd.to_numeric(d[c], errors="coerce")
            r[f"{c}_nonnull_frac"] = float(v.notna().mean())
    return r


def main(root):
    root = Path(root)
    out = []
    for p in sorted((root / "data" / "raw").glob("*/*.csv")):
        print("profiling", p.name, flush=True)
        out.append(profile(p))
    dest = root / "data" / "original_inventory"
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "profile.json").write_text(json.dumps(out, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1])
