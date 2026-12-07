"""
eval_kfall.py - run fall_detect.FallDetector on the KFall dataset (lower-back IMU, 100 Hz, +-16 g, acc in g).
Usage: python3 eval_kfall.py "<path to 'KFall Dataset/KFall Dataset'>"

Trial = one csv (S{subject}T{task}R{trial}). Tasks 20-34 are falls (labels give onset and impact frame),
all other tasks are activities of daily living (ADL).
Fall trial   : detected if the detector raises an event (level 1 = impact+posture, level 2 = +inactivity)
               at or after the labelled onset and within 2 s after the labelled impact.
ADL trial    : false alarm if it raises any event of that level.
"""
import sys, re, glob, os
import numpy as np, pandas as pd
from fall_detect import FallConfig, run_recording

root = sys.argv[1]
FALL_TASKS = set(range(20, 35))

# ---- labels ----
labels = {}
for f in sorted(glob.glob(f"{root}/label_data/*.xlsx")):
    subj = int(re.search(r"SA(\d+)_label", f).group(1))
    d = pd.read_excel(f)
    d.columns = ["task", "desc", "trial", "onset", "impact"]
    d["task"] = d["task"].ffill()
    for _, r in d.iterrows():
        m = re.search(r"\((\d+)\)", str(r["task"]))
        if not m or pd.isna(r["onset"]):
            continue
        labels[(subj, int(m.group(1)), int(r["trial"]))] = (int(r["onset"]), int(r["impact"]))

# ---- trials ----
trials = []
for f in sorted(glob.glob(f"{root}/sensor_data/SA*/S*T*R*.csv")):
    m = re.search(r"S(\d+)T(\d+)R(\d+)\.csv", os.path.basename(f))
    s, t, r = map(int, m.groups())
    d = pd.read_csv(f, usecols=["AccX", "AccY", "AccZ"])
    x = d.to_numpy(float)
    is_fall = t in FALL_TASKS
    lab = labels.get((s, t, r))
    if is_fall and lab is None:
        continue                                   # fall trial without labels: skip
    trials.append(dict(s=s, t=t, r=r, x=x, fall=is_fall, onset=lab[0] if lab else None, impact=lab[1] if lab else None))
nf = sum(t["fall"] for t in trials); na = len(trials) - nf
after = np.array([(len(t["x"]) - t["impact"]) / 100 for t in trials if t["fall"]])
print(f"trials: {len(trials)} ({nf} falls, {na} ADL), subjects: {len({t['s'] for t in trials})}")
print(f"fall trials with >=1 s / >=3 s of data after the impact: {np.mean(after >= 1):.0%} / {np.mean(after >= 3):.0%}  (median {np.median(after):.1f} s)")


def evaluate(cfg):
    """Returns dict of counts for level 1 and level 2."""
    out = {1: dict(tp=0, fn=0, fp=0, tn=0), 2: dict(tp=0, fn=0, fp=0, tn=0)}
    lead = {1: [], 2: []}
    per_task_fp = {}
    per_task_sens = {}
    for tr in trials:
        ev, _ = run_recording(tr["x"], cfg, chunk=100000)
        for lvl in (1, 2):
            es = [e for e in ev if e["level"] == lvl]
            if tr["fall"]:
                ok = [e for e in es if tr["onset"] / 100 <= e["t"] <= tr["impact"] / 100 + 2.0]
                if lvl == 2:
                    per_task_sens.setdefault(tr["t"], []).append(bool(ok))
                if ok:
                    out[lvl]["tp"] += 1
                    lead[lvl].append(ok[0]["t"] - tr["impact"] / 100)
                else:
                    out[lvl]["fn"] += 1
            else:
                if es:
                    out[lvl]["fp"] += 1
                    if lvl == 2:
                        per_task_fp[tr["t"]] = per_task_fp.get(tr["t"], 0) + 1
                else:
                    out[lvl]["tn"] += 1
    return out, lead, per_task_fp, per_task_sens


def summarize(name, out, lead):
    row = {"config": name}
    for lvl in (1, 2):
        o = out[lvl]
        row[f"L{lvl} sens %"] = round(100 * o["tp"] / max(1, o["tp"] + o["fn"]), 1)
        row[f"L{lvl} spec %"] = round(100 * o["tn"] / max(1, o["tn"] + o["fp"]), 1)
        row[f"L{lvl} FP"] = o["fp"]
    return row


configs = []
for thr, rff in ((1.8, False), (2.2, False), (2.5, False), (3.0, False), (2.5, True)):
    configs.append((f"impact>{thr} g, free-fall {'required' if rff else 'optional'}", FallConfig(fs_in=100, decim=1, in_units_g=True, impact_thr_g=thr, require_free_fall=rff)))

def _job(i):
    return evaluate(configs[i][1])

if __name__ == "__main__":
    from multiprocessing import Pool
    with Pool(min(len(configs), os.cpu_count() or 1)) as pool:
        results = pool.map(_job, range(len(configs)))
    rows = []
    default_detail = None
    for (name, cfg), (out, lead, fp_task, sens_task) in zip(configs, results):
        rows.append(summarize(name, out, lead))
        if name.startswith("impact>2.5 g, free-fall optional"):
            default_detail = (out, lead, fp_task, sens_task)
    df = pd.DataFrame(rows)
    df.to_csv("kfall_results.csv", index=False)
    pd.set_option("display.width", 220)
    print("\n", df.to_string(index=False))

    out, lead, fp_task, _ = default_detail
    for lvl in (1, 2):
        if lead[lvl]:
            print(f"\nlevel {lvl} (default config): event time vs labelled impact: median {np.median(lead[lvl]):+.2f} s, "
                  f"range {np.min(lead[lvl]):+.2f} to {np.max(lead[lvl]):+.2f} s  (0 = at impact; negative = before)")
    print("ADL tasks with level-2 false alarms (task id: trials):", dict(sorted(fp_task.items())))
    sens_task = default_detail[3]
    print("\nlevel-2 sensitivity per fall task (task id: detected/total):",
          {k: f"{sum(v)}/{len(v)}" for k, v in sorted(sens_task.items())})
