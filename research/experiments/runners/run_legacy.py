"""F2: reproduce legacy live_scg_3 (syntax-fixed copy, logic untouched) on all segments.

Differences vs original replay_log (documented in results/baseline/legacy_reproduction.md):
 D1 input comes from the unified loader (correct column mapping for all 6 schemas; original replay took the first 13
    columns, which is wrong for schemas B-E). Grid holes (rows absent in the file) are dropped like in the original
    stream; per-sensor NaN (firmware zero marker) is converted back to 0.000 so the legacy zero-hold logic runs as is.
 D2 segments come from the loader (split at holes > 0.1 s and backward time jumps); the original restarts at the
    same holes (Feed gap > 0.1 s).
 D3 FastProcessor skips the per-sample RLS preview loop (only the plot uses it). HR output is verified identical on
    a test segment (--verify).
Usage: py -I experiments/runners/run_legacy.py [--verify]
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

LAB = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(LAB))
from legacy import live_scg_3_fixed as L  # noqa: E402
from src.data.loader import load_all  # noqa: E402
from src.evaluation import metrics as M  # noqa: E402

# internal sensor order in legacy processor: 0 chest(selected), 1 device, 2 back, 3 other chest
VARIANTS = {
    "v3_default_c2": dict(chest="c2", hr_sensors=None, bpm_max=150),
    "v3_chests_only": dict(chest="c2", hr_sensors=(0, 3), bpm_max=150),
    "v3_chest2_only": dict(chest="c2", hr_sensors=(0,), bpm_max=150),
    "v3_default_bpm200": dict(chest="c2", hr_sensors=None, bpm_max=200),
}


class FastProcessor(L.SCGProcessor):
    hr_sensors = None

    def push(self, rows):  # same as original except the RLS loop and motion detector (preview only)
        x = np.asarray(rows, dtype=float)
        xyz = x[:, 1:1 + 3 * L.NSENS].copy()
        for i in range(len(xyz)):
            for sensor in range(L.NSENS):
                sl = slice(sensor * 3, sensor * 3 + 3)
                if np.any(xyz[i, sl] != 0):
                    self.last_raw[sl] = xyz[i, sl]
                    self.sensor_alive[sensor] = True
                else:
                    xyz[i, sl] = self.last_raw[sl]
        for sensor in range(L.NSENS):
            if not np.any(self.last_raw[sensor * 3:sensor * 3 + 3]):
                self.sensor_alive[sensor] = False
        ref_columns = [c for s in L.ref_sensors() for c in range(3 * s, 3 * s + 3)]
        if not self.started:
            self.scg_zi = L.init_filter_state(L.SCG_SOS, xyz[0])
            self.motion_zi = L.init_filter_state(L.MOTION_SOS, xyz[0, ref_columns])
            self.hr_zi = L.init_filter_state(L.HR_SOS, xyz[0])
            self.started = True
        hp, self.scg_zi = L.sosfilt(L.SCG_SOS, xyz, axis=0, zi=self.scg_zi)
        hr_band, self.hr_zi = L.sosfilt(L.HR_SOS, xyz, axis=0, zi=self.hr_zi)
        m = min(len(hr_band), L.HR_WINDOW_N)
        self.hr_buffer = np.roll(self.hr_buffer, -m, axis=0)
        self.hr_buffer[-m:] = hr_band[-m:]
        self.hr_filled = min(self.hr_filled + len(hr_band), L.HR_WINDOW_N)
        low, self.motion_zi = L.sosfilt(L.MOTION_SOS, xyz[:, ref_columns], axis=0, zi=self.motion_zi)
        ref_alive = np.array([self.sensor_alive[idx] for idx in L.ref_sensors()], dtype=bool)
        low = low * np.repeat(ref_alive, 3).astype(float)[None, :]
        chest = hp[:, 0:3]
        self._append(chest, chest, low)
        return chest, chest

    def _hr_score(self):
        if self.hr_sensors is None:
            return super()._hr_score()
        alive = self.sensor_alive.copy()
        self.sensor_alive = np.array([a and (i in self.hr_sensors) for i, a in enumerate(alive)])
        try:
            return super()._hr_score()
        finally:
            self.sensor_alive = alive


def segment_rows(seg, chest):
    """Rebuild the 13-column firmware stream for this segment (legacy order handled by its own column map)."""
    present = ~np.isnan(seg.acc).all(axis=(1, 2))
    acc = np.nan_to_num(seg.acc[present].reshape(-1, 12), nan=0.0)
    t_us = np.round(seg.t[present] * 1e6)
    c = L.CHEST_COLS[chest]
    o = L.OTHER_CHEST_COLS[chest]
    rows = np.column_stack([t_us, acc[:, c:c + 3], acc[:, 6:9], acc[:, 9:12], acc[:, o:o + 3]])
    return rows, seg.t[present]


def run_segment(seg, variant, fast=True):
    cfg = VARIANTS[variant]
    L.BPM_MAX = cfg["bpm_max"]
    rows, t = segment_rows(seg, cfg["chest"])
    if len(rows) < (L.HR_WINDOW_SECONDS + 2) * L.FS:
        return []
    proc = FastProcessor() if fast else L.SCGProcessor()
    if fast:
        proc.hr_sensors = cfg["hr_sensors"]
    out = []
    for i in range(0, len(rows) - L.FS + 1, L.FS):
        proc.push(rows[i:i + L.FS])
        st = proc.estimate(force=True)
        if st:
            j = i + L.FS - 1
            out.append(dict(seg_id=seg.seg_id, rec_id=seg.rec_id, session=seg.session, t=float(t[j]),
                            hr_display=np.nan if st[0] is None else st[0], status=st[1], conf=st[2]))
    return out


def verify():
    seg = [s for s in load_all() if s.seg_id == "R05_s1"][0]
    short = type(seg)(**{**seg.__dict__, "t": seg.t[:60000], "acc": seg.acc[:60000], "polar": seg.polar[:60000],
                         "activity": seg.activity[:60000]})
    a = pd.DataFrame(run_segment(short, "v3_default_c2", fast=True))
    b = pd.DataFrame(run_segment(short, "v3_default_c2", fast=False))
    same = np.allclose(a["hr_display"], b["hr_display"], equal_nan=True) and (a["status"] == b["status"]).all()
    print("fast == original on R05 first 120 s:", same, len(a))
    return same


def main():
    if "--verify" in sys.argv:
        verify()
        return
    segs = load_all(min_duration_s=12)
    outdir = LAB / "results/baseline"
    outdir.mkdir(parents=True, exist_ok=True)
    all_rows = []
    t0 = time.time()
    for v in VARIANTS:
        res = Parallel(n_jobs=10)(delayed(run_segment)(s, v) for s in segs)
        df = pd.DataFrame([r for rr in res for r in rr])
        df["variant"] = v
        all_rows.append(df)
        print(v, len(df), f"{time.time() - t0:.0f}s", flush=True)
    est = pd.concat(all_rows, ignore_index=True)
    # two readings: as displayed (holding included) and trusted-only (holding / unreliable / None -> abstain)
    est["hr_trusted"] = np.where(est["status"].isin(["locked", "guess"]), est["hr_display"], np.nan)
    est.to_csv(outdir / "legacy_estimates.csv", index=False)
    print("saved", len(est))


if __name__ == "__main__":
    main()
