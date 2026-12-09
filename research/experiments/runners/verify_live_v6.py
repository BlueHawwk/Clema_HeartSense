"""E45: streaming engine (../live/heartsense_live/engine.py) vs batch v6 (H3) on single-segment recordings, per second."""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from joblib import Parallel, delayed
LAB = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(LAB)); sys.path.insert(0, str(LAB.parent / "live"))
from src.data.loader import load_recording
from heartsense_live.engine import HRv6Engine
RECS = ["R07", "R08", "R09", "R10", "R11", "R12", "R13", "R14", "R15", "R16"]


def stream(r):
    s = max(load_recording(r), key=lambda s: s.duration)
    present = np.ones(len(s.t), bool)                      # all grid rows; missing sensors = 0.000 like the firmware
    rows = np.column_stack([np.round(s.t[present] * 1e6), np.nan_to_num(s.acc[present].reshape(-1, 12))])
    eng = HRv6Engine(); out = []
    for a in range(0, len(rows), 137):                      # odd chunk size on purpose
        out += eng.push(rows[a:a + 137])
    d = pd.DataFrame(out); d["seg_id"] = s.seg_id; d["t"] = (d.t_s + s.t[present][0]).round(2)
    return d


if __name__ == "__main__":
    S = pd.concat(Parallel(n_jobs=6)(delayed(stream)(r) for r in RECS))
    B = pd.concat([pd.read_csv(LAB / "results/tables/final_v6_rerun.csv"), pd.read_csv(LAB / "results/tables/new_2026_12/E40_v6.csv")])
    B = B[B.seg_id.isin(S.seg_id.unique())].copy(); B["t"] = B.t.round(2)
    m = B.merge(S[["seg_id", "t", "hr", "conf", "reliable"]], on=["seg_id", "t"], suffixes=("_b", "_s"))
    m["d"] = (m.hr_b - m.hr_s).abs()
    print("matched seconds", len(m), "of batch", len(B), "stream", len(S))
    rows = []
    for r, g in m.groupby("rec_id"):
        g = g.dropna(subset=["ref"])
        rows.append(dict(rec=r, within1=f"{(g.d <= 1).mean():.0%}", within3=f"{(g.d <= 3).mean():.0%}", mae_batch=round((g.hr_b - g.ref).abs().mean(), 2),
                         mae_stream=round((g.hr_s - g.ref).abs().mean(), 2), rel_stream=f"{g.reliable.mean():.0%}"))
    print(pd.DataFrame(rows).to_string(index=False))
    g = m.dropna(subset=["ref"]); print("ALL MAE batch", round((g.hr_b - g.ref).abs().mean(), 2), "stream", round((g.hr_s - g.ref).abs().mean(), 2))
    m.to_csv(LAB / "results/tables/verify_live_v6.csv", index=False)
