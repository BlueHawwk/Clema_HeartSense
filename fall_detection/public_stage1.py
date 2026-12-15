"""
public_stage1.py - how often does the stage-1 trigger (build_windows.triggers) fire on public real recordings?

Sources (raw files, not committed):
  SisFall : <root>/SA01/D05_SA01_R01.txt ... ; ADXL345 columns 1-3, 200 Hz, g = count * 32/8192; D = ADL, F = fall.
            Sensor at the waist (belt buckle). 200 Hz -> 100 Hz by block average.
  MHEALTH : mHealth_subjectN.log ; chest accelerometer columns 1-3 in m/s^2, 50 Hz, label column 24
            (0 = no activity, ignored). 50 Hz -> 100 Hz by linear interpolation.

Output (printed + results/public_stage1.txt):
  - trigger count per hour for each activity at base thresholds 1.6 / 1.9 / 2.5 g (filtered norm, 20 Hz low-pass)
  - SisFall falls: fraction of trials whose peak passes each threshold (a trial-level check of stage 1, not a detector score)

Usage: python3 public_stage1.py --sisfall <SisFall_dataset dir> --mhealth <MHEALTHDATASET dir> [--out results/public_stage1.txt]
"""
import argparse
import glob
import io
import os
import re
from collections import defaultdict

import numpy as np

import build_windows as B

G0 = 9.80665
THR = (1.6, 1.9, 2.5)

SIS_ADL = {
    "D01": "walk slow", "D02": "walk fast", "D03": "jog slow", "D04": "jog fast",
    "D05": "stairs slow", "D06": "stairs fast", "D07": "sit half chair slow", "D08": "sit half chair fast",
    "D09": "sit low chair slow", "D10": "sit low chair fast", "D11": "sit, collapse into chair",
    "D12": "sit, lie slowly, sit", "D13": "sit, lie quickly, sit", "D14": "back to side and back",
    "D15": "bend knees and up", "D16": "bend (straight legs) and up", "D17": "get in/out of car",
    "D18": "stumble while walking", "D19": "gentle jump",
}
MH = {1: "stand", 2: "sit", 3: "lie", 4: "walk", 5: "stairs", 6: "waist bend", 7: "arm raise",
      8: "knee bend", 9: "cycling", 10: "jog", 11: "run", 12: "jump front-back"}


def load_sisfall(path):
    txt = open(path, "r", errors="ignore").read().replace(";", "")
    a = np.genfromtxt(io.StringIO(txt), delimiter=",")
    a = a[:, :3] * (32.0 / 8192.0)                       # ADXL345, +-16 g, 13 bit -> g
    m = (len(a) // 2) * 2
    return a[:m].reshape(-1, 2, 3).mean(1)               # 200 -> 100 Hz


def trig_stats(x_g):
    ks, n = B.triggers(x_g)
    peaks = np.array([n[k:k + 30].max() for k in ks]) if ks else np.array([])
    return peaks, float(n.max())


def report(title, hours, counts, lines):
    lines.append(f"\n{title}")
    lines.append(f"{'activity':28s} {'hours':>7s}" + "".join(f"{'>=%.1f g/h' % t:>12s}" for t in THR))
    for k in sorted(counts, key=lambda s: str(s)):
        h = hours[k]
        c = counts[k]
        lines.append(f"{str(k):28s} {h:7.2f}" + "".join(f"{c[i] / h:12.1f}" if h > 0 else f"{'-':>12s}" for i in range(len(THR))))
    H = sum(hours.values())
    tot = [sum(counts[k][i] for k in counts) for i in range(len(THR))]
    lines.append(f"{'ALL':28s} {H:7.2f}" + "".join(f"{tot[i] / H:12.1f}" for i in range(len(THR))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sisfall")
    ap.add_argument("--mhealth")
    ap.add_argument("--out", default="results/public_stage1.txt")
    a = ap.parse_args()
    lines = []

    if a.sisfall:
        hours = defaultdict(float)
        counts = defaultdict(lambda: [0] * len(THR))
        fall_peaks = defaultdict(list)
        adl_files = 0
        for f in sorted(glob.glob(os.path.join(a.sisfall, "S*", "*.txt"))):
            m = re.match(r"([DF]\d\d)_(S[AE]\d\d)_R\d\d\.txt", os.path.basename(f))
            if not m:
                continue
            code, subj = m.groups()
            x = load_sisfall(f)
            peaks, pmax = trig_stats(x)
            if code[0] == "D":
                adl_files += 1
                hours[f"{code} {SIS_ADL[code]}"] += len(x) / B.FS / 3600
                for i, t in enumerate(THR):
                    counts[f"{code} {SIS_ADL[code]}"][i] += int(np.sum(peaks >= t))
            else:
                fall_peaks[code].append(pmax)
        report(f"SisFall ADL (waist, {adl_files} trials): stage-1 triggers per hour", hours, counts, lines)
        lines.append("\nSisFall falls (waist): fraction of trials whose filtered peak reaches the threshold")
        lines.append(f"{'fall type':12s} {'trials':>7s}" + "".join(f"{'>=%.1f g' % t:>10s}" for t in THR) + f"{'median peak':>13s}")
        allp = []
        for code in sorted(fall_peaks):
            p = np.array(fall_peaks[code]); allp += list(p)
            lines.append(f"{code:12s} {len(p):7d}" + "".join(f"{np.mean(p >= t):10.2f}" for t in THR) + f"{np.median(p):13.1f}")
        p = np.array(allp)
        lines.append(f"{'ALL':12s} {len(p):7d}" + "".join(f"{np.mean(p >= t):10.2f}" for t in THR) + f"{np.median(p):13.1f}")

    if a.mhealth:
        hours = defaultdict(float)
        counts = defaultdict(lambda: [0] * len(THR))
        for f in sorted(glob.glob(os.path.join(a.mhealth, "mHealth_subject*.log"))):
            d = np.loadtxt(f)
            acc, lab = d[:, 0:3] / G0, d[:, 23].astype(int)
            # split into contiguous labelled segments
            cuts = np.where(np.diff(lab) != 0)[0] + 1
            for seg in np.split(np.arange(len(lab)), cuts):
                L = lab[seg[0]]
                if L == 0 or len(seg) < 100:
                    continue
                x50 = acc[seg]
                t50 = np.arange(len(x50)) / 50.0
                t100 = np.arange(0, t50[-1], 0.01)
                x = np.stack([np.interp(t100, t50, x50[:, j]) for j in range(3)], 1)
                peaks, _ = trig_stats(x)
                key = f"L{L:02d} {MH[L]}"
                hours[key] += len(x) / B.FS / 3600
                for i, t in enumerate(THR):
                    counts[key][i] += int(np.sum(peaks >= t))
        report("MHEALTH (chest, 10 subjects): stage-1 triggers per hour", hours, counts, lines)
        lines.append("(50 Hz interpolated to 100 Hz; segment edges can add a trigger or two)")

    out = "\n".join(lines)
    print(out)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    open(a.out, "w").write(out + "\n")


if __name__ == "__main__":
    main()
