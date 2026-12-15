"""
build_windows.py - stage 1 trigger + fixed windows for the stage-2 classifier.

Stage 1 (cheap, runs all the time): causal 20 Hz low-pass of the 3 axes, trigger when the norm crosses
BASE_THR_G upward (refractory 1 s). The base threshold is low on purpose; each window keeps its peak so
a higher trigger threshold can be applied later by filtering on `peak_g`.

Window: 3 s at 100 Hz around the trigger (1 s before, 2 s after), raw 3-axis acceleration in g.
If the recording ends early the window is padded with its last sample (`short` = True).

Sources
  sim   : MuJoCo falls from sim_fall_mujoco.py, back sensor (+-16 g), 500 Hz -> 100 Hz by block average
  (other sources: call windows_from(x_g, fall_interval) on any (N,3) array in g at 100 Hz)

Labels
  y = 1 : trigger inside a labelled fall (sim: push .. impact + 1 s)
  y = 0 : trigger in an ADL trial
  y = -1: trigger in a fall trial outside that interval (bounces, getting up) - ignored in training

Output: windows.npz with X (N,300,3) float32, y, source, subject, task, peak_g, short
"""
import argparse

import numpy as np
from scipy.signal import butter, sosfilt

FS = 100
PRE, POST = 100, 200
BASE_THR_G = 1.6
REFRACTORY = FS * 1
SOS = butter(2, 20.0, fs=FS, output="sos")


def triggers(x_g):
    """x_g: (N,3) in g at 100 Hz. Returns trigger sample indices and the filtered norm."""
    n = np.linalg.norm(sosfilt(SOS, x_g, axis=0), axis=1)
    above = n > BASE_THR_G
    cross = np.where(above[1:] & ~above[:-1])[0] + 1
    out, last = [], -10 ** 9
    for k in cross:
        if k - last >= REFRACTORY:
            out.append(k)
            last = k
    return out, n


def cut(x_g, k):
    a, b = k - PRE, k + POST
    seg = x_g[max(a, 0):min(b, len(x_g))]
    left = max(0, -a)
    right = max(0, b - len(x_g))
    short = right > 0
    if left:
        seg = np.vstack([np.repeat(seg[:1], left, 0), seg])
    if right:
        seg = np.vstack([seg, np.repeat(seg[-1:], right, 0)])
    return seg.astype(np.float32), short


def windows_from(x_g, fall_interval=None):
    """All trigger windows of one recording. fall_interval=(t0,t1) in seconds or None for ADL."""
    ks, n = triggers(x_g)
    rows = []
    for k in ks:
        w, short = cut(x_g, k)
        t = k / FS
        if fall_interval is None:
            y = 0
        else:
            y = 1 if fall_interval[0] <= t <= fall_interval[1] else -1
        rows.append((w, y, float(n[k:k + 30].max()), short))
    return rows


def sim_job(args):
    seed, = args
    import sim_fall_mujoco as S
    rng = np.random.default_rng(seed)
    arr, meta = S.simulate(rng)
    b = arr[:, 9:12] / S.G0                                     # back sensor, g, 500 Hz
    m = (len(b) // 5) * 5
    b100 = b[:m].reshape(-1, 5, 3).mean(1)
    if not (meta["end_tilt_deg"] > 55 and meta["stand_tilt_deg"] < 3 and meta["t_impact_s"] is not None):
        return []
    iv = (meta["t_push_s"], meta["t_impact_s"] + 1.0)
    return [(w, y, pk, sh, 1000 + seed, 99) for (w, y, pk, sh) in windows_from(b100, iv)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim-n", type=int, default=0)
    ap.add_argument("--out", default="windows.npz")
    a = ap.parse_args()
    from multiprocessing import Pool
    rows = []
    if a.sim_n:
        with Pool(2) as p:
            for r in p.map(sim_job, [(s,) for s in range(a.sim_n)], chunksize=10):
                rows += [x + ("sim",) for x in r]
    X = np.stack([r[0] for r in rows])
    np.savez_compressed(a.out, X=X, y=np.array([r[1] for r in rows]), peak_g=np.array([r[2] for r in rows], np.float32),
                        short=np.array([r[3] for r in rows]), subject=np.array([r[4] for r in rows]),
                        task=np.array([r[5] for r in rows]), source=np.array([r[6] for r in rows]))
    y = np.array([r[1] for r in rows]); src = np.array([r[6] for r in rows])
    print("windows:", X.shape)
    for s in sorted(set(src)):
        m = src == s
        print(f"  {s:6s} total {m.sum():6d} | fall {np.sum(y[m] == 1):5d} | non-fall {np.sum(y[m] == 0):6d} | ignored {np.sum(y[m] == -1):5d}")


if __name__ == "__main__":
    main()
