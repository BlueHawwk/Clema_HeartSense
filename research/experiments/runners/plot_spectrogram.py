"""Diagnostic: fused envelope spectrogram vs Polar and cadence."""
import sys
from pathlib import Path
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
LAB = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(LAB))
from experiments import sct_lab as X
from src.methods import spectral_tracker as ST

segs = {s.seg_id: s for s in X.segments()}
pres = {p["seg_id"]: p for p in X.load_pre(10)}
ids = sys.argv[1:] or ["R07_s1", "R01_s3", "R09_s1", "R04_s1"]
fig, axs = plt.subplots(len(ids), 2, figsize=(18, 4 * len(ids)), squeeze=False)
for k, sid in enumerate(ids):
    pre, seg = pres[sid], segs[sid]
    for j, (band, axes) in enumerate([((2,), ("z",)), ((1,), ("z",))]):
        F, _ = ST.fuse(pre, {**ST.DEFAULT, "bands": band, "axes": axes, "sensors": (0, 1, 2), "fusion": "mean"})
        ax = axs[k, j]
        ax.imshow(np.log(F.T + 1e-3), aspect="auto", origin="lower", cmap="magma",
                  extent=[pre["t"][0], pre["t"][-1], ST.GRID[0], ST.GRID[-1]])
        idx = np.clip(((pre["t"] - 3 - seg.t[0]) * 500).astype(int), 0, len(seg.t) - 1)
        ax.plot(pre["t"], seg.polar[idx], "c", lw=1.5, label="Polar")
        cad = ST.GRID[np.argmax(pre["M"], axis=1)]
        ax.plot(pre["t"], cad, "w.", ms=1.5, label="motion peak")
        ax.set_title(f"{sid} {seg.activity[len(seg.activity)//2]} band {ST.BANDS[band[0]]} z, sensors c1,c2,dev")
        ax.legend(loc="upper right", fontsize=7)
plt.tight_layout(); out = LAB / f"results/plots/spectrogram_{'_'.join(ids)}.png"; plt.savefig(out, dpi=70); print(out)
