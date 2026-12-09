"""Common evaluation: align 1 Hz estimates with Polar and compute metrics per activity / recording.

Estimate table (pandas DataFrame) columns: seg_id, rec_id, session, t (s, time the estimate is AVAILABLE, causal),
hr (bpm or NaN = abstain), conf (0..1 or NaN).
Reference: Polar sample-and-hold value at time t + lag_s (lag_s > 0: Polar reports later than the estimate).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

OCTAVE_TOL = 0.08


def attach_reference(est: pd.DataFrame, segments, lag_s=0.0):
    """Adds columns ref (bpm), activity. Rows without Polar get ref=NaN (excluded from accuracy, reported)."""
    by_id = {s.seg_id: s for s in segments}
    refs, acts = np.full(len(est), np.nan), np.empty(len(est), dtype=object)
    for seg_id, g in est.groupby("seg_id"):
        s = by_id[seg_id]
        i_ref = np.round((g["t"].to_numpy() + lag_s - s.t[0]) * s.fs).astype(int)
        i_act = np.clip(np.round((g["t"].to_numpy() - s.t[0]) * s.fs).astype(int), 0, len(s.t) - 1)
        ok = (i_ref >= 0) & (i_ref < len(s.t))
        r = np.full(len(g), np.nan)
        r[ok] = s.polar[i_ref[ok]]
        refs[g.index.to_numpy() if False else est.index.get_indexer(g.index)] = r
        acts[est.index.get_indexer(g.index)] = s.activity[i_act]
    out = est.copy()
    out["ref"] = refs
    out["activity"] = acts
    return out


def summarize(df: pd.DataFrame):
    """df needs hr, ref. Coverage = share of seconds with reference where the method gave a number."""
    base = df[np.isfinite(df["ref"])]
    n = len(base)
    ok = base[np.isfinite(base["hr"])]
    res = {"n_seconds": n, "coverage": len(ok) / n if n else np.nan}
    if len(ok) < 3:
        return res
    e = ok["hr"].to_numpy() - ok["ref"].to_numpy()
    ratio = ok["hr"].to_numpy() / ok["ref"].to_numpy()
    res.update(
        mae=float(np.mean(np.abs(e))), rmse=float(np.sqrt(np.mean(e ** 2))), bias=float(np.mean(e)),
        medae=float(np.median(np.abs(e))),
        loa_low=float(np.mean(e) - 1.96 * np.std(e)), loa_high=float(np.mean(e) + 1.96 * np.std(e)),
        within5=float(np.mean(np.abs(e) <= 5)), within10=float(np.mean(np.abs(e) <= 10)),
        gross20=float(np.mean(np.abs(e) > 20)),
        octave=float(np.mean((np.abs(ratio - 0.5) < OCTAVE_TOL) | (np.abs(ratio - 2) < 2 * OCTAVE_TOL))),
        pearson=float(stats.pearsonr(ok["hr"], ok["ref"])[0]) if ok["ref"].std() > 0 else np.nan,
        spearman=float(stats.spearmanr(ok["hr"], ok["ref"])[0]) if ok["ref"].std() > 0 else np.nan,
    )
    return res


def report(df: pd.DataFrame, by=("activity",)):
    rows = []
    for key, g in df.groupby(list(by)):
        r = summarize(g)
        r.update(dict(zip(by, key if isinstance(key, tuple) else (key,))))
        rows.append(r)
    allr = summarize(df)
    allr.update({b: "ALL" for b in by})
    rows.append(allr)
    cols = list(by) + ["n_seconds", "coverage", "mae", "rmse", "bias", "medae", "within5", "within10", "gross20",
                       "octave", "pearson", "spearman", "loa_low", "loa_high"]
    return pd.DataFrame(rows).reindex(columns=cols)


def activity_balanced_score(df: pd.DataFrame, main=("sitting", "standing", "walking")):
    """Selection criterion: mean MAE over main activities + worst-activity MAE, coverage-penalised."""
    maes, covs = [], []
    for a in main:
        r = summarize(df[df["activity"] == a])
        if "mae" in r:
            maes.append(r["mae"]); covs.append(r["coverage"])
    if not maes:
        return np.nan
    return float(0.5 * np.mean(maes) + 0.5 * np.max(maes) + 10 * max(0, 0.8 - min(covs)))


def coverage_curve(df: pd.DataFrame, levels=np.linspace(0.1, 1.0, 10)):
    """Error vs coverage when keeping the most confident fraction of seconds."""
    base = df[np.isfinite(df["ref"]) & np.isfinite(df["hr"])].copy()
    base = base.sort_values("conf", ascending=False)
    out = []
    for c in levels:
        k = max(1, int(round(c * len(base))))
        e = np.abs(base["hr"].iloc[:k] - base["ref"].iloc[:k])
        out.append(dict(coverage=c, mae=float(e.mean()), within5=float((e <= 5).mean())))
    return pd.DataFrame(out)


def best_lag(est: pd.DataFrame, segments, lags=np.arange(-10, 16, 1.0)):
    """MAE as a function of the Polar lag (to be fitted on development data only)."""
    out = []
    for L in lags:
        df = attach_reference(est, segments, L)
        r = summarize(df)
        out.append(dict(lag=L, mae=r.get("medae", np.nan)))  # median AE: robust to gross errors
    out = pd.DataFrame(out)
    return float(out.loc[out["mae"].idxmin(), "lag"]), out
