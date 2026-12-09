"""Prototype H22 (upper-bound style: template learned from reliable windows of the SAME segment, whole segment)."""
import json, sys
from pathlib import Path
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
LAB = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(LAB))
from experiments import sct_lab as X
from src.methods import spectral_tracker as ST
from src.methods import physio_prior as PP
from src.methods import beat_template as BT

V1 = json.loads((LAB / "experiments/configs/final_sct.json").read_text())["params"]
V1 = {k: tuple(v) if isinstance(v, list) else v for k, v in V1.items()}
segs = {s.seg_id: s for s in X.segments()}; pres = {p["seg_id"]: p for p in X.load_pre(10)}
ids = sys.argv[1:] or ["R04_s1", "R06_s1", "R03_s1", "R02_s1", "R09_s1"]
fig, axs = plt.subplots(len(ids), 3, figsize=(24, 4 * len(ids)), squeeze=False)
for k, sid in enumerate(ids):
    s, pre = segs[sid], pres[sid]
    t, hr1, conf1 = ST.estimate(pre, V1)
    D = PP.cadence_dominance(pre, V1)
    ok = (conf1 >= 0.4) & (D <= 0.5) & np.isfinite(hr1)
    y = BT.band_z(s)
    ends = np.round((pre["t"] - s.t[0]) * 500).astype(int)
    T, chans = BT.learn_template(y, ends, hr1, ok)
    idx = np.clip(((pre["t"] - 3 - s.t[0]) * 500).astype(int), 0, len(s.t) - 1); ref = s.polar[idx]
    F0, _ = ST.fuse_acf(pre, {**ST.DEFAULT, **V1})
    if T is None:
        print(sid, "no template (reliable windows:", ok.sum(), ")"); continue
    env = BT.matched_envelope(y, T, chans)
    F1 = BT.acf_scores(env, len(pre["t"]))
    for j, (F, nm) in enumerate(((F0, "ACF raw envelope"), (F1, "ACF of matched-filter output"))):
        ax = axs[k, j]
        ax.imshow(F.T, aspect="auto", origin="lower", cmap="magma", vmin=0, vmax=np.percentile(F, 99), extent=[pre["t"][0], pre["t"][-1], 40, 200])
        ax.plot(pre["t"], ref, "c", lw=1.3)
        hit = np.mean(np.abs(ST.GRID[np.argmax(F, 1)] - ref) <= 5)
        ax.set_title(f"{sid} {nm} argmax hit {hit:.2f} (reliable win {ok.sum()})")
    axs[k, 2].plot(T); axs[k, 2].set_title(f"template, chans {chans}")
    print(sid, "done", ok.sum(), flush=True)
plt.tight_layout(); out = LAB / "results/plots/proto_template.png"; plt.savefig(out, dpi=50); print(out)
