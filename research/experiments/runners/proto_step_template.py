"""Prototype H5: spectrogram before/after step-template subtraction (raw-band domain vs envelope domain)."""
import sys
from pathlib import Path
import numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy.ndimage import uniform_filter1d
LAB = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(LAB))
from experiments import sct_lab as X
from src.methods import spectral_tracker as ST
from src.methods.step_template import step_events, subtract_templates

def env_of(y):
    e = np.sqrt(np.maximum(uniform_filter1d(np.nan_to_num(y) ** 2, 20, axis=0), 0))
    return e[::10]

def spec(e, W=500, H=50):
    out = []
    f = np.fft.rfftfreq(4096, 1/50)*60
    for a in range(0, len(e)-W, H):
        w = e[a:a+W]; med = np.median(w, 0); w = np.minimum(w, 3*med+1e-12); w = w - w.mean(0)
        F = (np.abs(np.fft.rfft(w*np.hanning(W)[:, None], 4096, axis=0))**2)
        F = F / F.sum(0, keepdims=True)
        out.append(np.interp(ST.GRID, f, F.mean(1)))
    return np.array(out)

segs = {s.seg_id: s for s in X.segments()}
ids = sys.argv[1:] or ["R09_s1", "R01_s3", "R04_s1"]
fig, axs = plt.subplots(len(ids), 3, figsize=(20, 4*len(ids)), squeeze=False)
for k, sid in enumerate(ids):
    s = segs[sid]
    steps, _ = step_events(s.acc)
    acc = s.acc[:, :3, 2]                                    # z of chest1, chest2, device
    y = ST._causal_band(acc[:, :, None], 20, 60)[:, :, 0]
    e0 = env_of(y)
    y1 = subtract_templates(y, steps, K=8)
    e1 = env_of(y1)
    e2 = subtract_templates(e0, (steps/10).astype(int), K=8, fs=50.0)
    print(sid, 'steps', len(steps), 'median step interval s', np.median(np.diff(steps))/500)
    t0 = s.t[0]
    for j, (e, name) in enumerate([(e0, "raw envelope"), (e1, "template on raw band"), (e2, "template on envelope")]):
        P = spec(e)
        ax = axs[k, j]
        ax.imshow(np.log(P.T/P.max(1)[None,:]+1e-3), aspect="auto", origin="lower", cmap="magma",
                  extent=[t0+10, t0+10+len(P), 40, 200])
        tt = t0 + 10 + np.arange(len(P))
        idx = np.clip(((tt-3-t0)*500).astype(int), 0, len(s.t)-1)
        ax.plot(tt, s.polar[idx], "c", lw=1.2)
        ax.set_title(f"{sid}: {name}")
plt.tight_layout(); out = LAB/"results/plots/proto_step_template.png"; plt.savefig(out, dpi=65); print(out)
