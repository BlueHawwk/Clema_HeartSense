"""Overview of R11-R16: per-second motion intensity (chest mean / back), step cadence (back), Polar HR."""
import sys
from pathlib import Path
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.signal import butter, sosfiltfilt
LAB = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(LAB))
from src.data.loader import load_recording
sos = butter(2, [0.5, 5], btype="band", fs=500, output="sos")
fig, ax = plt.subplots(6, 1, figsize=(16, 20))
for k, r in enumerate(["R11", "R12", "R13", "R14", "R15", "R16"]):
    segs = load_recording(r, use_cache=False)
    print(r, [(s.seg_id, round(s.duration, 1)) for s in segs])
    s = max(segs, key=lambda s: s.duration)
    mag = np.linalg.norm(np.nan_to_num(s.acc), axis=2)
    lo = sosfiltfilt(sos, mag, axis=0)
    n = len(s.t) // 500
    rms = np.sqrt((lo[: n * 500] ** 2).reshape(n, 500, 4).mean(1))
    cad = []
    for i in range(n):
        a, b = max(0, (i - 4) * 500), min(len(lo), (i + 4) * 500)
        x = lo[a:b, 3] - lo[a:b, 3].mean(); f = np.fft.rfftfreq(8192, 1 / 500); P = np.abs(np.fft.rfft(x, 8192)) ** 2
        m = (f > 0.6) & (f < 3.5); cad.append(60 * f[m][np.argmax(P[m])] if rms[i, 3] > 0.3 else np.nan)
    t = np.arange(n)
    a = ax[k]; a.plot(t, rms[:, :3].mean(1) * 20, label="chest motion x20"); a.plot(t, rms[:, 3] * 20, label="back motion x20")
    a.plot(t, cad, ".", ms=3, label="back step freq (/min)"); a.plot(s.t[::500][:n], s.polar[::500][:n], "k", label="Polar HR")
    a.set_title(f"{r} {s.seg_id}"); a.legend(loc="upper left", fontsize=8); a.set_ylim(0, 200); a.grid(alpha=.3)
    np.save(LAB / f"data/processed/motion_{r}.npy", np.c_[t, rms, cad])
plt.tight_layout(); plt.savefig(LAB / "results/figures/new_2026_12/overview.png", dpi=70)
