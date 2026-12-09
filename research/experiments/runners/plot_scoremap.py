"""Diagnostic: fused ACF score map (no cadence penalty) with Polar, motion rhythm harmonics, and final estimate."""
import json, sys
from pathlib import Path
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
LAB = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(LAB))
from experiments import sct_lab as X
from src.methods import spectral_tracker as ST

cfg = json.loads((LAB / "experiments/configs/final_sct.json").read_text())["params"]
cfg = {k: tuple(v) if isinstance(v, list) else v for k, v in cfg.items()}
segs = {s.seg_id: s for s in X.segments()}
pres = {p["seg_id"]: p for p in X.load_pre(10)}
ids = sys.argv[1:] or ["R04_s1", "R02_s1", "R03_s1", "R06_s1", "R06_s2"]
fig, axs = plt.subplots(len(ids), 1, figsize=(18, 4.2 * len(ids)))
for ax, sid in zip(axs, ids):
    pre, s = pres[sid], segs[sid]
    F, _ = ST.fuse_acf(pre, {**ST.DEFAULT, **cfg})
    ax.imshow(F.T, aspect="auto", origin="lower", cmap="magma", vmin=0, vmax=np.percentile(F, 99),
              extent=[pre["t"][0], pre["t"][-1], 40, 200])
    idx = np.clip(((pre["t"] - 3 - s.t[0]) * 500).astype(int), 0, len(s.t) - 1)
    ax.plot(pre["t"], s.polar[idx], "c", lw=2, label="Polar")
    cad = ST.GRID[np.argmax(pre["M"], 1)]
    for k, st in ((0.5, ":"), (1, "--"), (2, "-.")):
        ax.plot(pre["t"], k * cad, "w" + st, lw=0.7, label=f"{k}x motion rhythm")
    t, hr, conf = ST.estimate(pre, cfg)
    ax.plot(t, hr, "lime", lw=1, label="SCT-ACF v1")
    ax.set_ylim(40, 200); ax.set_title(f"{sid} ({s.activity[len(s.activity)//2]})"); ax.legend(loc="upper right", fontsize=7)
plt.tight_layout(); out = LAB / "results/plots/scoremap_marching.png"; plt.savefig(out, dpi=60); print(out)
