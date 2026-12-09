"""One measurement session: feeds the engine, keeps the history for the display and writes the session CSV.

Session CSV (one row per second, written live, complete after Ctrl+C or closing the window):
  time_s            seconds since the first sample
  clock             local wall-clock time (ISO 8601)
  hr_bpm            estimated heart rate (empty = no sensor data)
  reliable          1 = the estimate is trustworthy (show it to the user), 0 = indicative only
  confidence        tracker posterior mass within +-3 bpm of the estimate (0..1)
  source            'scg' = measured from the chest; 'activity' = steps dominate, a weak activity prior is used
  activity          sitting | standing | walking | fast walking | rest
  steps_per_min     step rate while moving (empty at rest)
  motion_ms2        movement intensity (RMS of |a| 0.7-4 Hz)
  tilt_deg          trunk tilt vs upright (used for sitting / standing)
  polar_bpm         reference strap value at that second (empty without a strap)
  label             manual label typed in the window (keys s/t/w/f/m/n)
  best_channel, dominance   diagnostics of the heart-rate algorithm
"""
from __future__ import annotations

import collections
import csv
import datetime
import time
from pathlib import Path

import numpy as np

from .engine import HRv6Engine
from .sources import Shared

POLAR_LAG_S = 3.0          # the estimate describes the last 10 s, so it trails the strap by ~3 s (used for errors)
COLUMNS = ["time_s", "clock", "hr_bpm", "reliable", "confidence", "source", "activity", "steps_per_min",
           "motion_ms2", "tilt_deg", "polar_bpm", "label", "best_channel", "dominance"]


def _fmt(x, nd=1):
    return "" if x is None or (isinstance(x, float) and not np.isfinite(x)) else (f"{x:.{nd}f}" if isinstance(x, float) else x)


class Session:
    def __init__(self, csv_path: Path | None = None):
        self.eng = HRv6Engine()
        self.res: list[dict] = []
        self.polar_hist = collections.deque(maxlen=20000)          # (t_s, bpm)
        self.raw_z = collections.deque(maxlen=500 * 6)             # chest-1 z, last 6 s (display only)
        self.t_first = None
        self.csv_path = csv_path
        self._f = self._w = None
        if csv_path is not None:
            self._f = open(csv_path, "w", newline="", encoding="utf-8")
            self._w = csv.writer(self._f)
            self._w.writerow(COLUMNS)

    def polar_at(self, t):
        for tt, p in reversed(self.polar_hist):
            if tt <= t:
                return p
        return None

    def feed(self, rows, polar_rows, sh: Shared):
        if self.t_first is None:
            self.t_first = rows[0, 0]
        t_rel = (rows[-1, 0] - self.t_first) / 1e6
        if polar_rows is not None:
            ok = np.isfinite(polar_rows)
            if ok.any():
                self.polar_hist.append((t_rel, float(polar_rows[ok][-1])))
        elif sh.polar_now() is not None:
            self.polar_hist.append((t_rel, float(sh.polar_now())))
        self.raw_z.extend(rows[:, 3])
        new = self.eng.push(rows)
        for r in new:
            r["polar"] = self.polar_at(r["t_s"])
            r["polar_lagged"] = self.polar_at(r["t_s"] - POLAR_LAG_S)
            r["label"] = sh.label
            self.res.append(r)
            if self._w is not None:
                self._w.writerow([_fmt(r["t_s"], 2), datetime.datetime.now().isoformat(timespec="seconds"),
                                  _fmt(r["hr"], 0), int(r["reliable"]), _fmt(r["conf"], 3), r["source"], r["activity"],
                                  _fmt(r["steps_per_min"], 0), _fmt(r["motion"], 3), _fmt(r["tilt_deg"], 1),
                                  _fmt(r["polar"], 0), r["label"], r["best_channel"], _fmt(r["dominance"], 3)])
        if new and self._f is not None:
            self._f.flush()
        return new

    def stats(self):
        """(MAE all, MAE reliable, share reliable, n seconds with a strap value) - errors use the 3 s lag."""
        e, er = [], []
        for r in self.res:
            if r["polar_lagged"] is not None and np.isfinite(r["hr"]):
                e.append(abs(r["hr"] - r["polar_lagged"]))
                if r["reliable"]:
                    er.append(e[-1])
        frac = np.mean([r["reliable"] for r in self.res]) if self.res else None
        return (float(np.mean(e)) if e else None, float(np.mean(er)) if er else None, frac, len(e))

    def close(self):
        if self._f is not None:
            self._f.close()
            self._f = None

    def summary(self):
        mae, mae_r, frac, n = self.stats()
        if not self.res:
            return "no results (less than 10 s of data)"
        s = f"{len(self.res)} s of results, reliable {frac:.0%} of the time"
        if mae is not None and n > 10:
            s += f", error vs strap {mae:.1f} bpm (reliable: {mae_r:.1f} bpm)" if mae_r is not None else f", error vs strap {mae:.1f} bpm"
        if self.csv_path is not None:
            s += f"\nsaved: {self.csv_path}"
        return s


def console_line(r):
    hr = "  --" if not np.isfinite(r["hr"]) else f"{r['hr']:4.0f}"
    pol = "" if r.get("polar") is None else f"  strap {r['polar']:.0f}"
    steps = f"{r['steps_per_min']:4.0f}/min" if np.isfinite(r["steps_per_min"]) else "     -  "
    flag = "RELIABLE " if r["reliable"] else "uncertain"
    return (f"{r['t_s']:8.1f}s  HR {hr}  {flag}  conf {r['conf']:.2f}  {r['activity']:<12s} steps {steps}"
            f"  [{r['best_channel']}]{pol}")


def default_session_path(out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir / f"session_{time.strftime('%Y%m%d_%H%M%S')}.csv"
