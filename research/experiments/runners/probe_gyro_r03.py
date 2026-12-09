"""Probe: does the gyroscope (gyrocardiography, GCG) see the heartbeat better than the accelerometer (SCG)?
Only R03 (11 min walking + marching, old hardware) was recorded with the gyroscope on. Per 10 s window, the off-cadence
ACF argmax of one channel is a hit if within +-5 BPM of the Polar (lag 3 s); and v6 with gyro channels added to the
SQI pool. Writes results/tables/full/probe_gyro_r03.csv."""
import sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(LAB))
from src.bench import core as C
from src.bench.features import _band, envs
from src.full import common as FC, f00_v6
from src.full.f42_back_sensor import _maps, _near, _sqi
warnings.simplefilter("ignore")
rows = []; frames = []
for sid in [s for s in FC.segment_ids() if s.startswith("R03")]:
    ctx = FC.Ctx(sid); c = ctx.c
    g = ctx.seg.gyro[:, :3, :]                                     # chest sensors, 3 axes
    near = _near(ctx.cad, ctx.moving)
    ch = {}
    for lo, hi in ((5, 15), (10, 30), (20, 60)):
        for ax, an in enumerate("xyz"):
            ch[f"gyro_{an}_{lo}-{hi}"] = envs(_band(g[:, :, ax], lo, hi))["rms"][:len(c["t"])]
    ch["acc_z_20-60"] = c["rms_b20"][:, :3]
    ch["acc_z_30-80"] = c["rms_b30"][:, :3]
    _, v6 = FC.frames(ctx, f00_v6.run(ctx))
    ref = v6.ref.to_numpy()
    for n, X in ch.items():
        P = _maps(ctx, X.astype(float))
        Pn = np.where(near[:, None, :], -np.inf, np.nan_to_num(P, nan=-np.inf))
        am = FC.G[np.argmax(Pn, 2)]
        hit = np.abs(am - ref[:, None]) <= 5
        ok = np.isfinite(ref)
        for st, m in (("all", ok), ("moving", ok & ctx.moving)):
            rows.append(dict(seg=sid, channel=n, state=st, best_sensor_hit=hit[m].max(1).mean().round(3) if m.any() else np.nan,
                             mean_sensor_hit=hit[m].mean().round(3) if m.any() else np.nan, n=int(m.sum())))
    # v6 + gyro (best band per axis set) in both pools
    extra = np.concatenate([ch["gyro_x_10-30"], ch["gyro_y_10-30"], ch["gyro_z_10-30"]], 1).astype(float)
    mv = np.concatenate([c["rms_b20"][:, :3], c["rms_b30"][:, :3], c["mf"]], 1).astype(float)
    rs = np.concatenate([mv, c["fb"]], 1).astype(float)
    for name, (m1, r1) in {"v6": (mv, rs), "v6+gyro": (np.concatenate([mv, extra], 1), np.concatenate([rs, extra], 1))}.items():
        Fm, hm = _sqi(_maps(ctx, m1), near); Fr, hr_ = _sqi(_maps(ctx, r1), near)
        F = np.where(ctx.moving[:, None], Fm, Fr)
        hr, conf, D = C.tail(F, hm | hr_, ctx.mot, ctx.Ms)
        f = C.frame(c, hr, conf, D); f["variant"] = name; frames.append(f)
R = pd.DataFrame(rows)
F = pd.concat(frames).dropna(subset=["ref"]); F["e"] = (F.hr - F.ref).abs()
print(R.groupby(["channel", "state"])[["best_sensor_hit", "mean_sensor_hit"]].mean().round(3).unstack().to_string())
print(F.groupby(["variant", "activity"]).e.mean().round(2).unstack().to_string())
R.to_csv(LAB / "results/tables/full/probe_gyro_r03.csv", index=False)
