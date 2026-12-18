"""
analyze_recording.py - run stage 1 and stage 2 on a vest recording and compare with the public data.

    python analyze_recording.py vest_run1.csv [--thr 1.9] [--sensor b] [--out results/vest_run1.txt]

Input: CSV from record_fall.py / record_4.py (t_us, c1x..bz in m/s^2, optional label column). Uses the back sensor (b) by default.
It prints: (1) sanity checks (rate, rest norm, clipping, dead sensor), (2) per label: hours, stage-1 wake-ups per hour and
stage-2 false alarms per hour (model in stage2_model.json), (3) the 7 features of the trigger windows next to the public
reference (reference_features.json), (4) when the alarms happened.
Labelled falls (mannequin_drop) are reported separately as "caught" instead of false alarms.
"""
import argparse
import json

import numpy as np
import pandas as pd

import build_windows as B
import stage2_features as SF

G0 = 9.80665
ap = argparse.ArgumentParser()
ap.add_argument("csv")
ap.add_argument("--thr", type=float, default=1.9)
ap.add_argument("--sensor", default="b", choices=["c1", "c2", "d", "b"])
ap.add_argument("--model", default="stage2_model.json")
ap.add_argument("--ref", default="reference_features.json")
ap.add_argument("--events", default=None, help="<name>_events.csv from record_fall.py (on-board detector of fall_live.ino) to compare with this analysis")
ap.add_argument("--out", default=None)
ap.add_argument("--fall-labels", default="mannequin_drop,fall", help="labels that count as real falls")
a = ap.parse_args()
FALL_LABELS = set(a.fall_labels.split(","))

out = []


def P(s=""):
    print(s)
    out.append(s)


df = pd.read_csv(a.csv, comment="#", on_bad_lines="skip")
cols = {"c1": ["c1x", "c1y", "c1z"], "c2": ["c2x", "c2y", "c2z"], "d": ["dx", "dy", "dz"], "b": ["bx", "by", "bz"]}[a.sensor]
df = df.dropna(subset=["t_us"] + cols).reset_index(drop=True)
t = df["t_us"].to_numpy(np.float64)
x = df[cols].to_numpy(np.float64)
lab = df["label"].astype(str).to_numpy() if "label" in df else np.array(["all"] * len(df))
# repair the time axis: a backwards step or a jump > 5 s (restart, corrupt line) is replaced by one nominal 2 ms step
dt = np.diff(t, prepend=t[0])
bad = (dt <= 0) | (dt > 5e6)
bad[0] = False
dt[bad] = 2000.0
t = t[0] + np.cumsum(dt)
n_bad_t = int(bad.sum())
n_zero = int((np.linalg.norm(x, axis=1) == 0).sum())          # all-zero lines: sensor lost for a moment, dropped
good = np.linalg.norm(x, axis=1) > 0
t, x, lab = t[good], x[good], lab[good]

# ---- sanity checks -----------------------------------------------------------------------------
dt = np.diff(t)
P(f"file {a.csv}: {len(df)} lines ({n_bad_t} timestamp jumps repaired, {n_zero} all-zero lines dropped), {t[-1] / 1e6 - t[0] / 1e6:.1f} s, sensor {a.sensor}")
P(f"  line rate {1e6 / np.median(dt):.0f}/s (median), gaps > 50 ms: {int((dt > 50000).sum())}")
nrm = np.linalg.norm(x, axis=1)
P(f"  dead sensor lines (all zero): {100 * n_zero / len(df):.1f} %")
quiet = pd.Series(nrm).rolling(500, center=True).std().to_numpy() < 0.15
if quiet.sum() > 100:
    P(f"  norm while standing still: median {np.median(nrm[quiet]) / G0:.3f} g (should be about 1.00)")
mx = np.abs(x).max()
P(f"  largest single-axis value {mx / G0:.2f} g" + ("   <-- looks like a +-2 g sensor (clipping), impacts will be cut off" if mx / G0 > 1.95 and mx / G0 < 2.05 else ""))
if n_zero > 0.5 * len(df):
    raise SystemExit("this sensor column is mostly zero: not connected or lost")

# ---- 500 Hz -> 100 Hz in 10 ms bins by time -----------------------------------------------------
bi = np.floor((t - t[0]) / 10000).astype(int)
nb = bi.max() + 1
cnt = np.bincount(bi, minlength=nb).astype(float)
xs = np.stack([np.bincount(bi, weights=x[:, k], minlength=nb) for k in range(3)], 1)
ok = cnt > 0
xs[ok] /= cnt[ok, None]
for k in range(3):                                  # fill empty bins (gaps) by interpolation
    xs[~ok, k] = np.interp(np.where(~ok)[0], np.where(ok)[0], xs[ok, k])
xg = xs / G0
first = np.full(nb, -1)
first[bi[::-1]] = np.arange(len(bi))[::-1]          # first line of each bin -> its label
blab = np.array([lab[i] if i >= 0 else "" for i in first])
for i in range(1, nb):
    if blab[i] == "":
        blab[i] = blab[i - 1]

# ---- stage 1 + stage 2 -------------------------------------------------------------------------
B.BASE_THR_G = a.thr
ks, nf = B.triggers(xg)
m = json.load(open(a.model))
mean, scale, coef = (np.array(m[k]) for k in ("mean", "scale", "coef"))
thr2 = m["threshold_logit"]
rows = []
for k in ks:
    w, short = B.cut(xg, k)
    rows.append((k, short, w))
W = np.array([r[2] for r in rows]) if rows else np.zeros((0, 300, 3), np.float32)
F = SF.features(W) if len(W) else np.zeros((0, 7))
logit = ((F - mean) / scale) @ coef + m["intercept"] if len(W) else np.zeros(0)
short = np.array([r[1] for r in rows], bool) if rows else np.zeros(0, bool)
alarm = (logit > thr2) & ~short
klab = np.array([blab[r[0]] for r in rows]) if rows else np.array([])

P(f"\nstage 1 threshold {a.thr} g, stage 2 logit threshold {thr2:.3f}; {len(ks)} wake-ups, {int(alarm.sum())} accepted as fall")
P(f"\n{'label':16s} {'hours':>7s} {'wake-ups':>9s} {'wake-ups/h':>11s} {'stage-2 alarms':>15s} {'alarms/h':>9s}")
for L in sorted(set(blab)):
    hrs = (blab == L).sum() / 100 / 3600
    mk = klab == L
    nw, na = int(mk.sum()), int((alarm & mk).sum())
    tag = "  (labelled FALL: alarms = caught)" if L in FALL_LABELS else ""
    P(f"{L:16s} {hrs:7.3f} {nw:9d} {nw / hrs if hrs else 0:11.0f} {na:15d} {na / hrs if hrs else 0:9.1f}{tag}")
fl = np.isin(klab, list(FALL_LABELS)) if len(klab) else np.zeros(0, bool)
if fl.any():
    P(f"\nlabelled falls: {int(fl.sum())} wake-ups, {int((alarm & fl).sum())} accepted by stage 2")
nonfall_h = np.sum(~np.isin(blab, list(FALL_LABELS))) / 100 / 3600
P(f"false alarms on non-fall labels: {int((alarm & ~fl).sum())} in {nonfall_h:.2f} h = {(alarm & ~fl).sum() / max(nonfall_h, 1e-9):.1f} per hour")

# ---- on-board detector vs this analysis --------------------------------------------------------
if a.events:
    ev = pd.read_csv(a.events)
    tk = t[0] + np.array([r[0] for r in rows]) * 10000.0        # trigger times of this analysis (us)
    used = set()
    agree = miss = 0
    dl = []
    for i in range(len(rows)):
        if short[i]:
            continue
        j = np.where(np.abs(ev["trig_t_us"].to_numpy() - tk[i]) < 50000)[0]
        j = [x for x in j if x not in used]
        if not j:
            miss += 1
            continue
        used.add(j[0])
        agree += int((ev["fall"].iloc[j[0]] == 1) == bool(alarm[i]))
        dl.append(abs(ev["logit"].iloc[j[0]] - logit[i]))
    P(f"\non-board detector vs this analysis: {len(ev)} board events, {int((~short).sum())} trigger windows here")
    P(f"  matched {len(used)}, same fall/no-fall decision on {agree}; windows here without a board event: {miss}; board events without a match here: {len(ev) - len(used)}")
    if dl:
        P(f"  largest logit difference on matched windows: {max(dl):.3f}")
    P("  (a window can differ when the board skipped lines or the first second after start; the two should otherwise agree)")

# ---- feature comparison with public data -------------------------------------------------------
try:
    ref = json.load(open(a.ref))
    use = ~short
    if use.sum() >= 5:
        P(f"\nfeatures of the {int(use.sum())} trigger windows (median [5%..95%]) vs public data")
        for j, nm in enumerate(SF.NAMES):
            own = np.percentile(F[use, j], [5, 50, 95])
            s = f"  {nm:20s} vest {own[1]:7.2f} [{own[0]:6.2f}..{own[2]:6.2f}]"
            for g in ("SisFall waist, non-fall", "MHEALTH chest, non-fall", "SisFall waist, falls"):
                q = ref["groups"][g]["q"][j]
                s += f" | {g.split(',')[0][:9]} {'fall' if 'falls' in g else 'adl'} {q[2]:6.2f} [{q[0]:6.2f}..{q[4]:6.2f}]"
            P(s)
        P("  (large gaps between vest and public ADL = sensor placement/mounting differs; compare per label, not overall)")
except FileNotFoundError:
    P("\n(no reference_features.json: skipping feature comparison; run make_reference.py)")

P("\nstage 2 alarms (time in recording, label, logit):")
for i in np.where(alarm)[0][:25]:
    P(f"  t = {rows[i][0] / 100:8.1f} s  {klab[i]:16s} logit {logit[i]:5.2f}  impact {F[i, 0]:.1f} g  posture change {F[i, 3]:.0f} deg")
if a.out:
    open(a.out, "w").write("\n".join(out) + "\n")
