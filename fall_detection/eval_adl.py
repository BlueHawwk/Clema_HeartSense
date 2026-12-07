"""False-alarm check on our own labelled recordings (walking / marching, no falls).
Usage: python3 eval_adl.py <dir with the recording csv files>
Reports, per sensor: peak |a| (g), share of samples at the +-2 g clip, and how many impact
candidates / level-1 / level-2 events the detector raises at several impact thresholds."""
import sys, glob, numpy as np, pandas as pd
from fall_detect import FallConfig, FallDetector, G0

root = sys.argv[1] if len(sys.argv) > 1 else "."
files = sorted(glob.glob(f"{root}/**/*.csv", recursive=True))
SENS = {"c1": ["c1x", "c1y", "c1z"], "c2": ["c2x", "c2y", "c2z"], "d": ["dx", "dy", "dz"], "b": ["bx", "by", "bz"]}
THR = [1.3, 1.6, 1.9]
tot_h = 0.0
rows = []
for f in files:
    d = pd.read_csv(f, usecols=lambda c: c in sum(SENS.values(), []) + ["label"], low_memory=False)
    d[sum(SENS.values(), [])] = d[sum(SENS.values(), [])].apply(pd.to_numeric, errors="coerce")
    d = d.dropna(subset=sum(SENS.values(), [])).reset_index(drop=True)   # a log can end on a cut-off line
    hours = len(d) / 500 / 3600
    tot_h += hours
    labels = d["label"].astype(str).value_counts().to_dict() if "label" in d else {}
    name = f.split("/")[-1][:34]
    for s, cols in SENS.items():
        x = d[cols].to_numpy(float)
        n = np.linalg.norm(x, axis=1) / G0
        res = dict(file=name, sensor=s, hours=round(hours, 3), peak_g=round(n.max(), 2),
                   p999_g=round(np.percentile(n, 99.9), 2), clipped_pct=round(100 * np.mean(np.abs(x).max(axis=1) >= 1.99 * G0), 3))
        for t in THR:
            det = FallDetector(FallConfig(impact_thr_g=t))
            for i in range(0, len(x), 5000):
                det.process(x[i:i + 5000])
            res[f"imp@{t}"] = det.n_impacts
            res[f"L1@{t}"] = sum(e["level"] == 1 for e in det.events)
            res[f"L2@{t}"] = sum(e["level"] == 2 for e in det.events)
        rows.append(res)
    print(name, "labels:", labels, flush=True)
df = pd.DataFrame(rows)
pd.set_option("display.width", 250, "display.max_columns", 30)
print(df.to_string(index=False))
print(f"\ntotal recording time: {tot_h:.2f} h")
for t in THR:
    print(f"impact candidates per hour at {t} g (sum over sensors / hours / 4): {df[f'imp@{t}'].sum() / tot_h / 4:.0f}  "
          f"| level-2 alarms: {df[f'L2@{t}'].sum()}")
df.to_csv("adl_false_alarm_report.csv", index=False)
