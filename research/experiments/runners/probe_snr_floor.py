"""Physical SNR probe: cardiac envelope amplitude at rest vs. envelope floor in the quietest gait phase (motion)."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.ndimage import uniform_filter1d
LAB = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(LAB))
from experiments import sct_lab as X
from src.methods import spectral_tracker as ST
from src.methods.cyclo import stride_phase

rows = []
for s in X.segments():
    if s.duration < 60:
        continue
    for band in ((10, 30), (20, 60), (30, 80), (50, 120)):
        y = ST._causal_band(s.acc, *band)
        for sens, name in ((0, "chest1"), (1, "chest2"), (2, "device")):
            e = np.sqrt(np.maximum(uniform_filter1d(np.nan_to_num(y[:, sens, 2]) ** 2, 20), 0))[::10]
            ph, _ = stride_phase(s.acc, len(e))
            act = pd.Series(s.activity[::10][:len(e)])
            for a in act.unique():
                m = (act == a).to_numpy()
                if m.sum() < 1500:
                    continue
                ee = e[m]
                r = dict(seg=s.seg_id, act=a, band=f"{band[0]}-{band[1]}", sensor=name,
                         p50=np.median(ee), p95=np.percentile(ee, 95))
                pp = ph[m]
                ok = ~np.isnan(pp)
                if ok.mean() > 0.5:
                    b = (pp[ok] * 24).astype(int)
                    med = np.array([np.median(ee[ok][b == k]) for k in range(24) if (b == k).sum() > 50])
                    r["quiet_phase_floor"] = med.min()
                    r["loud_phase"] = med.max()
                rows.append(r)
df = pd.DataFrame(rows)
df.to_csv(LAB / "results/exploration/snr_floor.csv", index=False)
pd.set_option("display.width", 200)
g = df.groupby(["act", "band"])[["p50", "p95", "quiet_phase_floor", "loud_phase"]].median()
rest = g.xs("sitting", level="act")["p95"]
g["floor_over_rest_cardiac_p95"] = [r["quiet_phase_floor"] / rest[b] if b in rest else np.nan for (a, b), r in g.iterrows()]
print(g.round(4).to_string())
