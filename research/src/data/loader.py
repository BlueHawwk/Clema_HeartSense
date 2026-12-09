"""Unified loader for all 6 raw CSV schemas (see docs/REPO_AUDIT.md section 4).

Explicit, documented transformations (raw files are never modified):
  T1 time: t = (t_us - t_us[0]) / 1e6. Corrupted t_us (R01: two values glued by a lost newline, non-monotonic or
     jumps > 1 h) are replaced by previous + 2 ms (same rule as legacy Feed). Rows are placed on a uniform 2 ms grid
     (index = round(t / 0.002)); grid cells without a row are NaN.
  T2 missing sensor: a row where all 3 axes of a sensor are exactly 0.000 is a firmware "no data" marker -> NaN.
  T3 segments: the grid is split at holes > MAX_HOLE_S (0.1 s, like legacy) and at changes of the 'recording' column.
     Holes <= 0.1 s stay NaN; use fill_short_gaps() to interpolate them explicitly.
  T4 polar_bpm stays sample-and-hold as recorded (NaN where empty). No shift, no interpolation here.
Cached as .npz in data/processed/validated/ (key = source sha256 prefix).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

LAB = Path(__file__).resolve().parents[2]
FS = 500.0
DT = 1.0 / FS
MAX_HOLE_S = 0.1
SENSORS = ("chest1", "chest2", "device", "back")
ACC_COLS = ["c1x", "c1y", "c1z", "c2x", "c2y", "c2z", "dx", "dy", "dz", "bx", "by", "bz"]
GYRO_COLS = ["c1gx", "c1gy", "c1gz", "c2gx", "c2gy", "c2gz", "dgx", "dgy", "dgz", "bgx", "bgy", "bgz"]
ACTIVITY_CLASSES = ("sitting", "standing", "walking", "walk_fast", "marching", "stand_sit", "unknown")


@dataclass
class Segment:
    rec_id: str
    seg_id: str
    session: str
    t: np.ndarray            # (n,) seconds since recording start, uniform 2 ms grid
    acc: np.ndarray          # (n, 4, 3) m/s^2, NaN = missing
    polar: np.ndarray        # (n,) bpm sample-and-hold, NaN = none
    activity: np.ndarray     # (n,) str, evaluation only (NEVER an estimator input)
    gyro: np.ndarray | None = None
    fs: float = FS
    meta: dict = field(default_factory=dict)

    @property
    def duration(self):
        return len(self.t) / self.fs

    def sensor_valid(self):
        """(n, 4) bool: sensor has data."""
        return ~np.isnan(self.acc).any(axis=2)


def _manifest():
    return pd.read_csv(LAB / "data/original_inventory/recordings_manifest.csv").set_index("recording_id")


def recording_ids():
    return list(_manifest().index)


def _activity_per_row(rec_id, labels, file_activity):
    """Evaluation-only activity: row label where informative, else file-level activity from the manifest."""
    lab = np.asarray(labels, dtype=object).astype(str)
    out = np.empty(len(lab), dtype=object)
    default = {"R01": "walking", "R02": "marching", "R03": "walking", "R04": "marching", "R05": "unknown",
               "R06": "walk_fast", "R07": "sitting", "R08": "standing", "R09": "walking", "R10": "walking"}.get(
        rec_id, file_activity if file_activity in ACTIVITY_CLASSES else "unknown")
    mapping = {"walking": "walking", "marching": "marching", "stand_sit": "stand_sit", "sitting": "sitting",
               "standing": "standing", "walk_slow": "walking", "walk_fast": "walk_fast"}
    for i, v in enumerate(lab):
        out[i] = mapping.get(v, default)
    # R01/R02 have a short leading 'none' before the labelled activity: keep file default (documented assumption)
    return out


def _parse(rec_id):
    man = _manifest().loc[rec_id]
    path = LAB / man["canonical_path"]
    d = pd.read_csv(path, low_memory=False)
    d = d.dropna(subset=ACC_COLS)                     # truncated last row (R02)
    t_us = pd.to_numeric(d["t_us"], errors="coerce").to_numpy(np.float64)
    # T1 repair of isolated glued rows (two lines merged by a lost newline): the row does not fit between its
    # neighbours while the neighbours are <= 20 ms apart -> previous + 2 ms. Out-of-order chunks written by the
    # recorder after a data loss are NOT repaired; segments are cut at every backward jump (see _build_segments).
    t = t_us.copy()
    repaired = 0
    for _ in range(3):
        prev, cur, nxt = t[:-2], t[1:-1], t[2:]
        bad = ~((prev < cur) & (cur < nxt)) & (prev < nxt) & (nxt - prev <= 20000)
        bad &= ~np.isfinite(cur) | (cur > nxt) | (cur < prev)
        ib = np.flatnonzero(bad) + 1
        if not len(ib):
            break
        t[ib] = t[ib - 1] + 2000.0
        repaired += len(ib)
    t = (t - t[0]) / 1e6
    acc = d[ACC_COLS].to_numpy(np.float64).reshape(-1, 4, 3)
    zero = (acc == 0).all(axis=2)
    acc[zero] = np.nan                                # T2
    gyro = d[GYRO_COLS].to_numpy(np.float64).reshape(-1, 4, 3) if all(c in d for c in GYRO_COLS) else None
    polar = pd.to_numeric(d["polar_bpm"], errors="coerce").to_numpy(np.float64)
    labels = d["label"].astype(str).to_numpy() if "label" in d else np.array(["none"] * len(d))
    rec_col = d["recording"].astype(str).to_numpy() if "recording" in d else None
    return dict(t=t, acc=acc, gyro=gyro, polar=polar, labels=labels, rec_col=rec_col, repaired=repaired,
                session=man["session_id"], activity=man["activity"], sha=man["sha256"])


def _intervals():
    """data/metadata/activity_intervals.csv: rec_id,t0,t1,activity (seconds from recording start). Used for the
    2026-12 files whose label column is 'none' throughout (rest/walk split from chest motion, see new12 runners)."""
    f = LAB / "data/metadata/activity_intervals.csv"
    if not f.exists():
        return {}
    d = pd.read_csv(f)
    return {r: list(zip(g.t0, g.t1, g.activity)) for r, g in d.groupby("rec_id")}


def _build_segments(rec_id, p):
    idx = np.round(p["t"] / DT).astype(np.int64)
    keep = np.ones(len(idx), dtype=bool)
    act = _activity_per_row(rec_id, p["labels"][keep], p["activity"])
    step = np.diff(idx)
    hole = (step * DT > MAX_HOLE_S) | (step <= 0)          # hole or backward jump (out-of-order chunk)
    cut = np.flatnonzero(hole) + 1
    if p["rec_col"] is not None:
        r = p["rec_col"][keep]
        cut = np.union1d(cut, np.flatnonzero(r[1:] != r[:-1]) + 1)
    bounds = [0, *cut.tolist(), len(idx)]
    segs = []
    for k, (a, b) in enumerate(zip(bounds[:-1], bounds[1:])):
        gi = idx[a:b] - idx[a]
        n = int(gi[-1]) + 1
        acc = np.full((n, 4, 3), np.nan)
        acc[gi] = p["acc"][keep][a:b]
        polar = np.full(n, np.nan)
        polar[gi] = p["polar"][keep][a:b]
        polar = pd.Series(polar).ffill(limit=10).to_numpy()   # only fills the tiny grid holes (<=20 ms)
        activity = np.full(n, "unknown", dtype=object)
        activity[gi] = act[a:b]
        activity = pd.Series(activity).replace("unknown", np.nan).ffill().fillna("unknown").to_numpy()
        iv = _intervals().get(rec_id)
        if iv is not None:                                  # evaluation-only labels derived for unlabelled mixed files
            tt = idx[a] * DT + np.arange(n) * DT
            for t0_, t1_, act_ in iv:
                activity[(tt >= t0_) & (tt < t1_)] = act_
        gyro = None
        if p["gyro"] is not None:
            gyro = np.full((n, 4, 3), np.nan)
            gyro[gi] = p["gyro"][keep][a:b]
        t0 = idx[a] * DT
        segs.append(Segment(rec_id=rec_id, seg_id=f"{rec_id}_s{k + 1}", session=p["session"],
                            t=t0 + np.arange(n) * DT, acc=acc, polar=polar, activity=activity, gyro=gyro,
                            meta=dict(grid_holes=int(n - (b - a)), repaired_t_us=p["repaired"], source_sha=p["sha"])))
    return segs


def load_recording(rec_id, min_duration_s=0.0, use_cache=True):
    man = _manifest().loc[rec_id]
    cache = LAB / "data/processed/validated" / f"{rec_id}_{man['sha256'][:12]}.npz"
    if use_cache and cache.exists():
        z = np.load(cache, allow_pickle=True)
        segs = []
        for k in range(int(z["n"])):
            g = z[f"gyro{k}"]
            segs.append(Segment(rec_id=rec_id, seg_id=str(z[f"id{k}"]), session=str(z["session"]), t=z[f"t{k}"],
                                acc=z[f"acc{k}"], polar=z[f"polar{k}"], activity=z[f"act{k}"],
                                gyro=None if g.size == 0 else g, meta=json.loads(str(z[f"meta{k}"]))))
    else:
        segs = _build_segments(rec_id, _parse(rec_id))
        cache.parent.mkdir(parents=True, exist_ok=True)
        arrs = {"n": len(segs), "session": segs[0].session}
        for k, s in enumerate(segs):
            arrs.update({f"t{k}": s.t, f"acc{k}": s.acc.astype(np.float32), f"polar{k}": s.polar,
                         f"act{k}": s.activity.astype(str), f"id{k}": s.seg_id, f"meta{k}": json.dumps(s.meta),
                         f"gyro{k}": np.empty(0) if s.gyro is None else s.gyro.astype(np.float32)})
        np.savez(cache, **arrs)
    for s in segs:
        s.acc = s.acc.astype(np.float64)
        s.activity = s.activity.astype(object)
    return [s for s in segs if s.duration >= min_duration_s]


def load_all(min_duration_s=20.0):
    out = []
    for r in recording_ids():
        out += load_recording(r, min_duration_s)
    return out


def fill_short_gaps(x, max_gap=25):
    """Linear interpolation of NaN runs <= max_gap samples along axis 0; longer runs stay NaN. Works on (n, ...)."""
    x = np.array(x, dtype=np.float64, copy=True)
    flat = x.reshape(len(x), -1)
    for j in range(flat.shape[1]):
        v = flat[:, j]
        nan = np.isnan(v)
        if not nan.any() or nan.all():
            continue
        s = pd.Series(v).interpolate(limit=max_gap, limit_area="inside")
        # interpolate(limit) fills the first max_gap of a longer run too -> undo for long runs
        m = np.concatenate([[0], nan.astype(np.int8), [0]])
        st, en = np.flatnonzero(np.diff(m) == 1), np.flatnonzero(np.diff(m) == -1)
        sv = s.to_numpy().copy()
        for a, b in zip(st, en):
            if b - a > max_gap:
                sv[a:b] = np.nan
        flat[:, j] = sv
    return flat.reshape(x.shape)
