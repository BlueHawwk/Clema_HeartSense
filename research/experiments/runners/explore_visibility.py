"""F3 exploration (uses Polar ONLY to measure where cardiac rhythm is visible; no estimator is tuned here).

For each segment, 10 s windows (hop 2 s), channel = sensor x {x,y,z,norm}, band in BANDS, envelope spectrum:
  hit      : spectral argmax within +-3 bpm of Polar
  oct_hit  : argmax within +-3 bpm of 2*Polar or Polar/2
  snr_db   : peak power within +-2 bpm of Polar vs median power 40-200 bpm
Plus cadence (0.7-4 Hz magnitude, all valid sensors) and HR-cadence overlap.
Output: results/exploration/visibility_windows.parquet|csv and summary tables.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.ndimage import uniform_filter1d

LAB = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(LAB))
from src.data.loader import load_all, SENSORS  # noqa: E402
from src.features.envelope import bandpass, window_spectrum, cadence  # noqa: E402

BANDS = [(5, 15), (10, 30), (20, 60), (30, 80), (50, 120), (80, 200)]
WIN_S, HOP_S, ENV_FS = 10.0, 2.0, 50.0
AXES = ("x", "y", "z", "norm")


def env_channels(acc, lo, hi):
    y = bandpass(acc.reshape(len(acc), -1), lo, hi).reshape(acc.shape)       # (n,4,3)
    sq = np.concatenate([y ** 2, np.sum(y ** 2, axis=2, keepdims=True)], axis=2)  # (n,4,4)
    nan = np.isnan(sq)
    e = np.sqrt(np.maximum(uniform_filter1d(np.where(nan, 0, sq), 20, axis=0), 0))          # 40 ms RMS
    e[nan] = np.nan
    return e[::10].reshape(-1, 16)                                            # 50 Hz, 16 channels


def run_segment(seg):
    if seg.duration < WIN_S + 2:
        return pd.DataFrame()
    envs = {b: env_channels(seg.acc, *b) for b in BANDS}
    mag = np.linalg.norm(seg.acc, axis=2)                                      # (n,4)
    low = bandpass(mag, 0.7, 4.0)[::10]
    n_env = len(envs[BANDS[0]])
    W, H = int(WIN_S * ENV_FS), int(HOP_S * ENV_FS)
    rows = []
    for a in range(0, n_env - W + 1, H):
        c = int((a + W / 2) * 10)
        ref = seg.polar[min(c, len(seg.polar) - 1)]
        if not np.isfinite(ref):
            continue
        cad, cstr, crms = cadence(low[a:a + W][:, ~np.isnan(low[a:a + W]).any(axis=0)])
        base = dict(seg_id=seg.seg_id, rec_id=seg.rec_id, session=seg.session, t=seg.t[0] + c / 500,
                    activity=seg.activity[min(c, len(seg.activity) - 1)], ref=ref, cadence=cad,
                    cad_strength=cstr, motion_rms=crms)
        for b in BANDS:
            f, P = window_spectrum(envs[b][a:a + W], ENV_FS)
            for ch in range(16):
                p = P[:, ch]
                if np.isnan(p).any():
                    continue
                k = int(np.argmax(p))
                near = np.abs(f - ref) <= 2
                rows.append(dict(base, band=f"{b[0]}-{b[1]}", sensor=SENSORS[ch // 4], axis=AXES[ch % 4],
                                 peak_bpm=f[k], hit=abs(f[k] - ref) <= 3,
                                 oct_hit=(abs(f[k] - 2 * ref) <= 3) | (abs(f[k] - ref / 2) <= 3),
                                 snr_db=10 * np.log10(p[near].max() / (np.median(p) + 1e-20))))
    return pd.DataFrame(rows)


def main():
    out = LAB / "results/exploration"
    out.mkdir(parents=True, exist_ok=True)
    segs = load_all(min_duration_s=12)
    dfs = Parallel(n_jobs=10)(delayed(run_segment)(s) for s in segs)
    df = pd.concat(dfs, ignore_index=True)
    df.to_csv(out / "visibility_windows.csv.gz", index=False)
    g = df.groupby(["activity", "band", "sensor", "axis"]).agg(hit=("hit", "mean"), oct=("oct_hit", "mean"),
                                                               snr=("snr_db", "median"), n=("hit", "size"))
    g.to_csv(out / "visibility_summary.csv")
    print(g.reset_index().sort_values(["activity", "hit"], ascending=[True, False]).groupby("activity").head(8).to_string())
    print(df.groupby(["activity", "band"])["hit"].mean().unstack().round(3).to_string())
    print(df.groupby(["activity", "sensor"])["hit"].mean().unstack().round(3).to_string())
    print(df.groupby(["activity", "axis"])["hit"].mean().unstack().round(3).to_string())
    w = df.drop_duplicates(["seg_id", "t"])
    for k in (0.5, 1.0, 2.0):
        w[f"ov{k}"] = np.abs(w["ref"] - k * w["cadence"]) <= 5
    print(w.groupby("activity")[["cadence", "cad_strength", "motion_rms", "ref", "ov0.5", "ov1.0", "ov2.0"]].mean().round(3).to_string())


if __name__ == "__main__":
    main()
