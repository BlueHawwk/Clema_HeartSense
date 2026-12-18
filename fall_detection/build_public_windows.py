"""
build_public_windows.py - stage-1 windows (3 s, 100 Hz, g) from raw SisFall, MHEALTH and simulated falls.

Stage 1 and the window cut are the ones in build_windows.py (20 Hz norm crossing 1.6 g, 1 s before / 2 s after).
Labels
  SisFall D trials (ADL)      : every trigger -> y = 0
  SisFall F trials (falls)    : the trigger with the highest peak -> y = 1 (the impact); other triggers -> y = -1 (ignored).
                                 SisFall has no impact labels, so this is a heuristic.
  MHEALTH (chest, no falls)   : every trigger -> y = 0 (label 0 = no activity is skipped)
  sim (back sensor, falls)    : trigger between push and impact + 1 s -> y = 1, others -> y = -1

Usage: python3 build_public_windows.py --sisfall <dir> --mhealth <dir> --sim-n 300 --thr 1.9 --out windows_public.npz
(the npz also stores the subject of every SisFall fall trial and the recorded hours per subject and activity)
"""
import argparse
import glob
import os
import re

import numpy as np

import build_windows as B
import public_stage1 as P


def sisfall_windows(root):
    rows = []
    fall_trials = []                       # subject of every fall trial, with or without a trigger
    hours = {}                             # (subject, task) -> hours of ADL recording
    for f in sorted(glob.glob(os.path.join(root, "S*", "*.txt"))):
        m = re.match(r"([DF]\d\d)_(S[AE]\d\d)_R\d\d\.txt", os.path.basename(f))
        if not m:
            continue
        code, subj = m.groups()
        x = P.load_sisfall(f)
        ks, n = B.triggers(x)
        if code[0] == "F":
            fall_trials.append(subj)
        else:
            hours[(subj, code)] = hours.get((subj, code), 0.0) + len(x) / B.FS / 3600
        if not ks:
            continue
        pk = [float(n[k:k + 30].max()) for k in ks]
        best = int(np.argmax(pk))
        for i, k in enumerate(ks):
            w, sh = B.cut(x, k)
            y = 0 if code[0] == "D" else (1 if i == best else -1)
            rows.append((w, y, pk[i], sh, subj, code, "sisfall"))
    return rows, fall_trials, hours


def mhealth_windows(root):
    rows = []
    hours = {}
    for f in sorted(glob.glob(os.path.join(root, "mHealth_subject*.log"))):
        subj = "MH" + re.findall(r"subject(\d+)", f)[0].zfill(2)
        d = np.loadtxt(f)
        acc, lab = d[:, 0:3] / P.G0, d[:, 23].astype(int)
        cuts = np.where(np.diff(lab) != 0)[0] + 1
        for seg in np.split(np.arange(len(lab)), cuts):
            L = lab[seg[0]]
            if L == 0 or len(seg) < 100:
                continue
            x50 = acc[seg]
            t50 = np.arange(len(x50)) / 50.0
            t100 = np.arange(0, t50[-1], 0.01)
            x = np.stack([np.interp(t100, t50, x50[:, j]) for j in range(3)], 1)
            ks, n = B.triggers(x)
            hours[(subj, f"L{L:02d}")] = hours.get((subj, f"L{L:02d}"), 0.0) + len(x) / B.FS / 3600
            for k in ks:
                w, sh = B.cut(x, k)
                rows.append((w, 0, float(n[k:k + 30].max()), sh, subj, f"L{L:02d}", "mhealth"))
    return rows, hours


def sim_rows(n):
    from multiprocessing import Pool
    rows = []
    with Pool(2) as p:
        for r in p.map(B.sim_job, [(s,) for s in range(n)], chunksize=10):
            rows += [(w, y, pk, sh, f"SIM{int(sub) - 1000:04d}", "sim", "sim") for (w, y, pk, sh, sub, _t) in r]
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sisfall")
    ap.add_argument("--mhealth")
    ap.add_argument("--sim-n", type=int, default=0)
    ap.add_argument("--out", default="windows_public.npz")
    ap.add_argument("--thr", type=float, default=1.6, help="stage-1 trigger threshold in g (set 1.9 for the deployed trigger)")
    a = ap.parse_args()
    B.BASE_THR_G = a.thr
    rows, fall_trials, hours = [], [], {}
    if a.sisfall:
        r, fall_trials, h = sisfall_windows(a.sisfall)
        rows += r
        hours.update(h)
    if a.mhealth:
        r, h = mhealth_windows(a.mhealth)
        rows += r
        hours.update(h)
    if a.sim_n:
        rows += sim_rows(a.sim_n)
    X = np.stack([r[0] for r in rows]).astype(np.float32)
    y = np.array([r[1] for r in rows])
    src = np.array([r[6] for r in rows])
    np.savez_compressed(a.out, X=X, y=y, peak_g=np.array([r[2] for r in rows], np.float32),
                        short=np.array([r[3] for r in rows]), subject=np.array([r[4] for r in rows]),
                        task=np.array([r[5] for r in rows]), source=src,
                        fall_trial_subject=np.array(fall_trials),
                        hours_subject=np.array([k[0] for k in hours]), hours_task=np.array([k[1] for k in hours]),
                        hours_value=np.array(list(hours.values()), np.float64), thr=a.thr)
    print("windows:", X.shape)
    for s in sorted(set(src)):
        m = src == s
        print(f"  {s:8s} total {m.sum():6d} | fall {np.sum(y[m] == 1):5d} | non-fall {np.sum(y[m] == 0):6d} | ignored {np.sum(y[m] == -1):5d}")


if __name__ == "__main__":
    main()
