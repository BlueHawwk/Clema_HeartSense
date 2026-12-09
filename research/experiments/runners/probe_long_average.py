"""Probe: is the cardiac rhythm present at all during walking/marching? 60 s spectral averaging, raw vs step-template.
Reports hit rate of argmax (+-4 bpm of mean Polar) per block."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.ndimage import uniform_filter1d
LAB = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(LAB))
from experiments import sct_lab as X
from src.methods import spectral_tracker as ST
from src.methods.step_template import step_events, subtract_templates
from joblib import Parallel, delayed

def env_of(y):
    return np.sqrt(np.maximum(uniform_filter1d(np.nan_to_num(y) ** 2, 20, axis=0), 0))[::10]

def specs(e, W=500, H=50):
    f = np.fft.rfftfreq(4096, 1/50)*60; out = []
    for a in range(0, len(e)-W, H):
        w = e[a:a+W]; med = np.median(w, 0); w = np.minimum(w, 3*med+1e-12); w = w-w.mean(0)
        F = np.abs(np.fft.rfft(w*np.hanning(W)[:, None], 4096, axis=0))**2; F = F/(F.sum(0, keepdims=True)+1e-30)
        out.append(np.stack([np.interp(ST.GRID, f, F[:, j]) for j in range(F.shape[1])], 1))
    return np.array(out)   # (nw, G, c)

def job(s):
    rows = []
    steps, _ = step_events(s.acc)
    for band in [(10, 30), (20, 60), (30, 80)]:
        y = ST._causal_band(s.acc.reshape(len(s.acc), -1), *band)      # 12 axes
        e0 = env_of(y)
        e1 = subtract_templates(e0, (steps/10).astype(int), K=8, fs=50.0)
        for name, e in (("raw", e0), ("tmpl", e1)):
            P = specs(e)
            valid = ~np.isnan(P).any(axis=(0, 1))
            P = np.nan_to_num(P)
            for chname, chs in (("chests_z", [2, 5]), ("all_z", [2, 5, 8]), ("all12", list(range(12)))):
                chs = [c for c in chs if valid[c]]
                if not chs: continue
                Q = P[:, :, chs].mean(2)
                for B in (10, 30, 60):
                    for a in range(0, len(Q)-B+1, B):
                        q = Q[a:a+B].mean(0)
                        tt = s.t[0] + 10 + np.arange(a, a+B)
                        idx = np.clip(((tt-3-s.t[0])*500).astype(int), 0, len(s.t)-1)
                        ref = np.nanmean(s.polar[idx])
                        if not np.isfinite(ref): continue
                        pk = ST.GRID[np.argmax(q)]
                        near = np.abs(ST.GRID-ref) <= 2
                        rows.append(dict(seg=s.seg_id, act=pd.Series(s.activity[idx]).mode()[0], band=f"{band}", dom=name,
                                         ch=chname, B=B, hit=abs(pk-ref) <= 4, snr=float(q[near].max()/np.median(q))))
    return rows

segs = [s for s in X.segments() if s.rec_id in X.DEV]
res = Parallel(n_jobs=8)(delayed(job)(s) for s in segs)
df = pd.DataFrame([r for rr in res for r in rr])
df.to_csv(LAB/"results/exploration/long_average_probe.csv", index=False)
pd.set_option("display.width", 250)
print(df.groupby(["act", "B", "dom", "band", "ch"]).hit.mean().unstack(["dom"]).round(2).to_string())
