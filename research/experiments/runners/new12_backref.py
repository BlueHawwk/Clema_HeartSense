"""E43: can the (now working, rigid) back sensor serve as a NOISE reference for the chest SCG band (20-60 Hz)?
Coherence back(x,y,z) -> chest z, and the share of chest 20-60 Hz power linearly predictable from the back
(multi-input Wiener: 1 - residual/total), per activity, chest1 / chest2 / device."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.signal import butter, sosfiltfilt, csd, welch
LAB = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(LAB))
from src.data.loader import load_recording, fill_short_gaps
sos = butter(4, [20, 60], btype="band", fs=500, output="sos")
rows = []


def ridge(Z, t, lam=1e-2):
    A = Z.T @ Z
    return np.linalg.solve(A + lam * np.trace(A) / len(A) * np.eye(len(A)), Z.T @ t)


for r in [f"R{i}" for i in range(11, 17)]:
    s = load_recording(r)[0]; a = np.nan_to_num(fill_short_gaps(s.acc)); y = sosfiltfilt(sos, a, axis=0)
    for st in range(0, len(y) - 5000, 5000):
        w = slice(st, st + 5000); act = s.activity[st + 2500]
        X = y[w, 3, :]                                        # back x,y,z
        for k, nm in enumerate(("chest1", "chest2", "device")):
            t = y[w, k, 2]
            f, Pxx = welch(t, 500, nperseg=512)
            coh = max(np.mean(np.abs(csd(X[:, j], t, 500, nperseg=512)[1][(f >= 20) & (f <= 60)]) ** 2 /
                              (welch(X[:, j], 500, nperseg=512)[1][(f >= 20) & (f <= 60)] * Pxx[(f >= 20) & (f <= 60)])) for j in range(3))
            # FIR Wiener from back xyz (lags -10..10) -> chest z, fitted and tested on halves
            L = np.arange(-10, 11); Z = np.stack([np.roll(X[:, j], l) for j in range(3) for l in L], 1)
            h = len(t) // 2
            coef = ridge(Z[:h], t[:h])
            pred = 1 - np.var(t[h:] - Z[h:] @ coef) / np.var(t[h:])
            # same with another chest sensor as reference (upper bound for "chest-chest" similarity)
            o = y[w, (k + 1) % 3, :]; Z2 = np.stack([np.roll(o[:, j], l) for j in range(3) for l in L], 1)
            c2 = ridge(Z2[:h], t[:h]); pred2 = 1 - np.var(t[h:] - Z2[h:] @ c2) / np.var(t[h:])
            rows.append(dict(rec=r, act=act, sensor=nm, coh_back=coh, pred_from_back=pred, pred_from_other_chest=pred2))
d = pd.DataFrame(rows); pd.set_option("display.width", 200)
print(d.groupby(["act", "sensor"])[["coh_back", "pred_from_back", "pred_from_other_chest"]].median().round(3).to_string())
d.to_csv(LAB / "results/tables/new_2026_12/E43_backref.csv", index=False)
