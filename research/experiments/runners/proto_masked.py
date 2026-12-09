"""Prototype H17: ACF score maps before / after gait-phase normalisation."""
import sys, pickle
from pathlib import Path
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
LAB = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(LAB))
from experiments import sct_lab as X
from src.methods import spectral_tracker as ST
from src.methods.cyclo import precompute_masked as precompute_cyclo

segs = {s.seg_id: s for s in X.segments()}
pres = {p["seg_id"]: p for p in X.load_pre(10)}
ids = sys.argv[1:] or ["R04_s1", "R06_s1", "R03_s1", "R09_s1"]
fig, axs = plt.subplots(len(ids), 2, figsize=(22, 4 * len(ids)), squeeze=False)
for k, sid in enumerate(ids):
    s, pre = segs[sid], pres[sid]
    cyc = precompute_cyclo(s)
    ch = [i for i, (sn, a) in enumerate(ST.CHANNELS) if a == "z"]
    raw = np.nanmean(0.5 * pre["A1"][:, [2, 3]][:, :, ch] + 0.5 * np.maximum(pre["A2"][:, [2, 3]][:, :, ch], 0), axis=(1, 2))
    cy = np.nanmean(0.5 * cyc["A1m"][:, [1, 2]][:, :, ch] + 0.5 * np.maximum(cyc["A2m"][:, [1, 2]][:, :, ch], 0), axis=(1, 2))
    idx = np.clip(((pre["t"] - 3 - s.t[0]) * 500).astype(int), 0, len(s.t) - 1)
    for j, (F, name) in enumerate(((raw, "raw ACF"), (cy, "masked quiet-phase ACF"))):
        ax = axs[k, j]
        ax.imshow(F.T, aspect="auto", origin="lower", cmap="magma", vmin=0, vmax=np.nanpercentile(F, 99),
                  extent=[pre["t"][0], pre["t"][-1], 40, 200])
        ax.plot(pre["t"], s.polar[idx], "c", lw=1.5)
        hits = np.mean(np.abs(ST.GRID[np.nanargmax(np.nan_to_num(F, nan=-9), 1)] - s.polar[idx]) <= 5)
        ax.set_title(f"{sid} {name}  argmax within 5 bpm: {hits:.2f}   quiet fraction {np.mean(cyc['quiet_frac']):.2f}")
    print(sid, "done", flush=True)
plt.tight_layout(); out = LAB / "results/plots/proto_masked.png"; plt.savefig(out, dpi=55); print(out)
