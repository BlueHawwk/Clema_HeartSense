"""Verify the streaming HREngine against the batch v4 evaluation (E19) on all recordings, fed in 50-row chunks
straight from the RAW CSV rows (firmware format), exactly as a device/host would."""
import sys, time
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(LAB))
from experiments import sct_lab as X
from src.engine.hr_engine import HREngine
from src.evaluation import metrics as M

rows, cpu = [], 0.0
for seg in X.segments():
    # every grid row is sent; missing sensors / dropped rows arrive as the firmware 0.000 marker (gaps <= 0.1 s)
    raw = np.column_stack([np.round(seg.t * 1e6), np.nan_to_num(seg.acc.reshape(-1, 12))])
    eng = HREngine()
    t0 = time.perf_counter()
    for a in range(0, len(raw), 50):
        for r in eng.push(raw[a:a + 50]):
            rows.append(dict(seg_id=seg.seg_id, rec_id=seg.rec_id, session=seg.session, t=seg.t[0] + r["t_s"], hr=r["hr"],
                             conf=r["conf"], reliable=r["reliable"], source=r["source"]))
    cpu += time.perf_counter() - t0
est = pd.DataFrame(rows)
df = M.attach_reference(est, X.segments(), X.lag())
total = sum(s.duration for s in X.segments())
print(f"CPU: {cpu:.0f} s for {total:.0f} s of data -> {1000 * cpu / total:.1f} ms per second of signal (Python)")
rep = M.report(df, ("activity",)); print("ENGINE  :", X.short(rep))
b = pd.read_csv(LAB / "results/tables/e19_v4_estimates.csv")
print("BATCH v4:", X.short(M.report(b, ("activity",))))
df["tr"] = df.t.round(1); b["tr"] = b.t.round(1)
m = df.merge(b[["seg_id", "tr", "hr"]].rename(columns={"hr": "hr_b"}), on=["seg_id", "tr"], how="inner")
d = (m.hr - m.hr_b).abs()
print(f"matched seconds {len(m)}; |engine-batch| <=1 bpm: {np.mean(d <= 1):.3f}, <=3: {np.mean(d <= 3):.3f}, >10: {np.mean(d > 10):.3f}")
rel = df[df.reliable & np.isfinite(df.ref)]
print("reliable-only per activity:", rel.assign(e=(rel.hr - rel.ref).abs()).groupby("activity").e.agg(["mean", "size"]).round(2).to_dict(),
      "coverage:", df.dropna(subset=["ref"]).groupby("activity").reliable.mean().round(2).to_dict())
df.to_csv(LAB / "results/tables/engine_v4_estimates.csv", index=False)
X.log("ENGINE_v4_streaming", "verify streaming engine vs batch", {"chunk": 50}, rep, dict(score2=X.score2(rep)), split="ALL")
