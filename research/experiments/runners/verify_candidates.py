"""E23: rigorous comparison of the finalists vs v4 on all 10 files.
Candidates (all data-free, same tail):
  K1 v4                 all sensors (reference)
  K2 A27                autogram + piCA, all sensors
  K3 v4_c1              v4 evidence from chest-1 only
  K4 v4_c1w             v4 with sensor weights c1:2, c2:1, dev:1, back:0 (chest-1 preferred, others as backup)
  K5 A27_noback         A27 without back
  K6 A27_c1w            A27 with weighted v4-core + piCA on c1,c2,dev
Motion reference for all: chest1+chest2+device (back excluded, E22).
Outputs: per-file MAE table, paired block-bootstrap 95% CI of MAE difference vs K1 per activity, reliable-mode
summary, cold-start (cache sliced at offsets every 45 s, 150 s runs)."""
import glob, pickle, sys
from pathlib import Path
import numpy as np, pandas as pd
from joblib import Parallel, delayed
LAB = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(LAB))
from src.bench import core as C, algos as A

PATHS = sorted(glob.glob(str(LAB / "data/processed/bench/*.pkl")))
MOT = (0, 1, 2)


def restrict(c, sens):
    cc = dict(c)
    cc["rms_b20"], cc["rms_b30"] = c["rms_b20"][:, list(sens)], c["rms_b30"][:, list(sens)]
    cc["fb"] = c["fb"][:, [b * 3 + s for b in range(8) for s in sens if s < 3]]
    return cc


def weighted_core(c, w):
    F0, has, per = C.channel_maps(c, ["rms_b20", "rms_b30"])          # per (nw, 8, G): b20 s0..3, b30 s0..3
    ww = np.array(list(w) * 2, float)
    valid = ~np.isnan(per).any(axis=2)
    W = valid * ww[None, :]
    F = (np.nan_to_num(per) * W[..., None]).sum(1) / np.maximum(W.sum(1, keepdims=True), 1e-9)
    return F, W.sum(1) > 0


def cand(name, c, ctx):
    F1 = ctx.setdefault("mf", C.channel_maps(c, ["mf"])[0])
    if name == "K1_v4":
        F0, has, _ = C.channel_maps(c, ["rms_b20", "rms_b30"]); return 0.7 * F0 + 0.3 * F1, has
    if name == "K2_A27":
        Fa, h = A.fb_autogram(c, ctx); Fp, _ = A.pica(c, ctx); return 0.5 * (Fa + Fp), h
    if name == "K3_v4_c1":
        F0, has, _ = C.channel_maps(restrict(c, (0,)), ["rms_b20", "rms_b30"]); return 0.7 * F0 + 0.3 * F1, has
    if name == "K4_v4_c1w":
        F0, has = weighted_core(c, (2, 1, 1, 0)); return 0.7 * F0 + 0.3 * F1, has
    if name == "K5_A27_noback":
        cc = restrict(c, (0, 1, 2)); Fa, h = A.fb_autogram(cc, ctx); Fp, _ = A.pica(cc, ctx); return 0.5 * (Fa + Fp), h
    if name == "K6_A27_c1w":
        cc = restrict(c, (0, 1, 2)); Fp, h = A.pica(cc, ctx)
        F0, has = weighted_core(c, (2, 1, 1, 0)); return 0.5 * (0.7 * F0 + 0.3 * F1) + 0.5 * Fp, has
    raise KeyError(name)


NAMES = ["K1_v4", "K2_A27", "K3_v4_c1", "K4_v4_c1w", "K5_A27_noback", "K6_A27_c1w"]


def run(c, names=NAMES):
    ctx = {}
    cm = dict(c); cm["low"] = c["low"][:, list(MOT)]
    ctx["mot"] = C.motion_feats(cm)
    out = {}
    for n in names:
        F, has = cand(n, c, ctx)
        hr, conf, D = C.tail(F, has, *ctx["mot"])
        out[n] = C.frame(c, np.where(has, hr, np.nan), conf, D)
    return out


def slice_cache(c, a, b):
    cc = {}
    for k, v in c.items():
        cc[k] = v[a:b] if isinstance(v, np.ndarray) and len(v) == len(c["t"]) else v
    return cc


def cold(path):
    c = pickle.load(open(path, "rb"))
    m = len(c["t"])
    out = []
    for a in range(0, max(1, m - 150 * 50), 45 * 50):
        cs = slice_cache(c, a, a + 150 * 50)
        if len(cs["t"]) < 160 * 50 - 500 and len(cs["t"]) < 150 * 50:
            continue
        for n, df in run(cs).items():
            df["since_start"] = df.t - cs["t"][0]; df["start"] = a; df["cand"] = n
            out.append(df)
    return out


if __name__ == "__main__":
    full = Parallel(n_jobs=7)(delayed(lambda p: run(pickle.load(open(p, "rb"))))(p) for p in PATHS)
    dfs = {n: pd.concat([f[n] for f in full], ignore_index=True) for n in NAMES}
    for n, d in dfs.items():
        d.to_csv(LAB / f"results/tables/verify_{n}.csv", index=False)
    # summary
    rows = [dict(C.summary(d, n)) for n, d in dfs.items()]
    pd.set_option("display.width", 260)
    print(pd.DataFrame(rows).to_string(index=False))
    # per-file
    pf = pd.DataFrame({n: d.dropna(subset=["ref"]).assign(e=lambda x: (x.hr - x.ref).abs()).groupby("rec_id").e.mean().round(2) for n, d in dfs.items()})
    print("\nper-file MAE (all seconds):\n", pf.to_string())
    pr = pd.DataFrame({n: d.dropna(subset=["ref"]).assign(e=lambda x: (x.hr - x.ref).abs(), rel=lambda x: (x.D.fillna(0) <= 0.6) & (x.conf >= 0.3))
                       .groupby("rec_id").apply(lambda g: f"{g.e[g.rel].mean():.1f}@{g.rel.mean():.0%}") for n, d in dfs.items()})
    print("\nper-file reliable MAE@coverage:\n", pr.to_string())
    pf.to_csv(LAB / "results/tables/verify_per_file.csv"); pr.to_csv(LAB / "results/tables/verify_per_file_reliable.csv")
    # paired block bootstrap (60 s blocks) of MAE difference vs K1, per activity group
    base = dfs["K1_v4"].dropna(subset=["ref"]).copy()
    base["blk"] = base.seg_id + "_" + (base.t // 60).astype(int).astype(str)
    rng = np.random.default_rng(0)
    out = []
    for n in NAMES[1:]:
        d = dfs[n].dropna(subset=["ref"]).copy()
        m = base.merge(d[["seg_id", "t", "hr"]], on=["seg_id", "t"], suffixes=("_b", "_c"))
        m["diff"] = (m.hr_c - m.ref).abs() - (m.hr_b - m.ref).abs()
        for act, g in list(m.groupby("activity")) + [("ALL", m)]:
            bl = g.groupby("blk")["diff"].agg(["sum", "size"])
            if len(bl) < 5:
                continue
            boots = []
            for _ in range(2000):
                s = bl.sample(len(bl), replace=True, random_state=int(rng.integers(1e9)))
                boots.append(s["sum"].sum() / s["size"].sum())
            out.append(dict(cand=n, activity=act, mean_diff=round(g["diff"].mean(), 2), ci_lo=round(np.percentile(boots, 2.5), 2),
                            ci_hi=round(np.percentile(boots, 97.5), 2), blocks=len(bl)))
    B = pd.DataFrame(out); B.to_csv(LAB / "results/tables/verify_bootstrap.csv", index=False)
    print("\nMAE difference vs v4 (negative = better), 95% block-bootstrap CI:\n", B.pivot(index="activity", columns="cand", values="mean_diff").to_string())
    print(B.assign(ci=B.ci_lo.astype(str) + ".." + B.ci_hi.astype(str)).pivot(index="activity", columns="cand", values="ci").to_string())
    # cold start
    cs = Parallel(n_jobs=7)(delayed(cold)(p) for p in PATHS)
    cs = pd.concat([d for r in cs for d in r], ignore_index=True).dropna(subset=["ref"])
    cs["e"] = (cs.hr - cs.ref).abs()
    late = cs[cs.since_start > 90].groupby(["cand", "activity", "seg_id", "start"]).e.mean()
    stuck = (late > 10).groupby(["cand", "activity"]).mean().unstack().round(2)
    early = cs[cs.since_start <= 40].groupby(["cand", "activity"]).e.mean().unstack().round(1)
    print("\ncold start: share of runs stuck (>10 bpm after 90 s):\n", stuck.to_string())
    print("\ncold start: MAE in first 40 s:\n", early.to_string())
    stuck.to_csv(LAB / "results/tables/verify_coldstart_stuck.csv")
