"""Run the default detector on every KFall trial and save all events with their posture-change features."""
import sys, os
ROOT = sys.argv[1]
sys.argv = ["x", ROOT]
import pandas as pd
import eval_kfall as ek
from fall_detect import FallConfig, run_recording
from multiprocessing import Pool

CFG = FallConfig(fs_in=100, decim=1, in_units_g=True)

def job(i):
    tr = ek.trials[i]
    ev, _ = run_recording(tr["x"], CFG, chunk=100000)
    rows = []
    for e in ev:
        r = dict(e); r.update(subject=tr["s"], task=tr["t"], trial=tr["r"], is_fall=tr["fall"])
        r["in_window"] = bool(tr["fall"] and tr["onset"] / 100 <= e["t"] <= tr["impact"] / 100 + 2.0)
        rows.append(r)
    return rows

if __name__ == "__main__":
    with Pool(2) as p:
        out = p.map(job, range(len(ek.trials)), chunksize=50)
    df = pd.DataFrame([r for rows in out for r in rows])
    df.to_csv("kfall_events.csv", index=False)
    print("saved", len(df), "events;", df.groupby(["level", "is_fall"]).size().to_dict())
