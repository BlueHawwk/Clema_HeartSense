"""HR from the 4-sensor vest with HREngine (SCT-ACF v4, person-independent, no Polar needed).

Replay a recording (any of the known CSV formats):
    py scripts/hr_live.py path/to/recording.csv            prints one line per second; error summary if polar_bpm exists
Live from the ESP32 (4_sensors.ino, 921600 baud):
    py scripts/hr_live.py COM7                             prints HR, writes hr_live_<time>.csv (Ctrl+C to stop)

Output per second: HR, confidence, RELIABLE flag (show the number to the user only when reliable),
source ('scg' = measured from the chest, 'activity' = steps dominate, HR partly from the activity model).
"""
from __future__ import annotations

import datetime
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.engine.hr_engine import HREngine  # noqa: E402

ACC = ["c1x", "c1y", "c1z", "c2x", "c2y", "c2z", "dx", "dy", "dz", "bx", "by", "bz"]


def fmt(r):
    hr = "--" if not np.isfinite(r["hr"]) else f"{r['hr']:5.0f}"
    flag = "RELIABLE" if r["reliable"] else "uncertain"
    return f"{r['t_s']:8.1f}s  HR {hr} bpm  conf {r['conf']:.2f}  {flag:9s}  source {r['source']:8s}  motion {r['motion']:.2f}"


def replay(path):
    import pandas as pd
    d = pd.read_csv(path, low_memory=False).dropna(subset=ACC)
    t = pd.to_numeric(d["t_us"], errors="coerce").to_numpy(float)
    acc = d[ACC].to_numpy(float)
    polar = pd.to_numeric(d["polar_bpm"], errors="coerce").to_numpy() if "polar_bpm" in d else None
    rows = np.column_stack([t, acc])
    eng = HREngine()
    res, t0 = [], t[0]
    for a in range(0, len(rows), 500):
        for r in eng.push(rows[a:a + 500]):
            print(fmt(r))
            res.append(r)
    if polar is not None and res:
        # align by elapsed time since the first row (restarts after gaps keep their own clock -> approximate)
        tt = (t - t[0]) / 1e6
        ref = np.array([polar[min(np.searchsorted(tt, r["t_s"] - 3.0), len(polar) - 1)] for r in res])
        hr = np.array([r["hr"] for r in res])
        rel = np.array([r["reliable"] for r in res])
        ok = np.isfinite(ref) & np.isfinite(hr)
        e = np.abs(hr - ref)[ok]
        er = np.abs(hr - ref)[ok & rel]
        print(f"\nvs Polar (approx. alignment): all seconds MAE {e.mean():.1f} bpm, within 5 bpm {np.mean(e <= 5):.0%}; "
              f"RELIABLE seconds: {np.mean(rel[ok]):.0%} of time, MAE {er.mean() if len(er) else float('nan'):.1f} bpm")


def live(port, baud=921600):
    import serial
    ser = serial.Serial(port, baud, timeout=0.05)
    name = f"hr_live_{datetime.datetime.now():%Y%m%d_%H%M%S}.csv"
    f = open(name, "w", buffering=1, encoding="utf-8")
    f.write("t_s,hr,conf,reliable,source,motion,cadence,dominance\n")
    eng, buf = HREngine(), b""
    print(f"reading {port}, logging to {name} (Ctrl+C to stop)")
    try:
        while True:
            buf += ser.read(8192)
            lines = buf.split(b"\n")
            buf = lines[-1]
            rows = []
            for ln in lines[:-1]:
                ln = ln.strip()
                if not ln or ln[:1] == b"#" or ln.startswith(b"t_us"):
                    continue
                p = ln.split(b",")
                if len(p) < 13:
                    continue
                try:
                    v = [float(x) for x in p[:13]]
                except ValueError:
                    continue
                if max(abs(x) for x in v[1:]) > 41.0:
                    continue
                rows.append(v)
            if rows:
                for r in eng.push(np.array(rows)):
                    print(fmt(r))
                    f.write(f"{r['t_s']},{r['hr']},{r['conf']:.3f},{int(r['reliable'])},{r['source']},{r['motion']:.3f},"
                            f"{r['cadence']:.1f},{r['dominance']:.3f}\n")
    except KeyboardInterrupt:
        pass
    finally:
        ser.close(); f.close(); print("saved", name)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__); sys.exit()
    arg = sys.argv[1]
    replay(arg) if Path(arg).is_file() else live(arg)
