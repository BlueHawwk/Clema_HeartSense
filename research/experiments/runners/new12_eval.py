"""E40: new hardware recordings R11-R16 (2026-12-04, session S09) - fresh independent test of the frozen best methods,
plus back-sensor variants (back as step/motion reference, back as heart channel). Nothing is tuned on these files."""
import glob, pickle, sys
from pathlib import Path
import numpy as np, pandas as pd
from joblib import Parallel, delayed
LAB = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(LAB))
from src.bench import core as C, v6, v5, algos2 as B
import experiments.runners.verify_candidates as V

NEW = [f"R{i}" for i in range(11, 17)]
PATHS = sorted(p for p in glob.glob(str(LAB / "data/processed/bench/*.pkl")) if Path(p).stem[:3] in NEW)


def with_motion(c, src):
    """replace the motion channels: 'chest' (default c1,c2,dev), 'back' (back only), 'all' (4 sensors, mean)."""
    cc = dict(c); low = c["low"]
    if src == "back":
        cc["low"] = np.repeat(low[:, 3:4], 4, axis=1)
    elif src == "all":
        m = np.nanmean(low, axis=1, keepdims=True) if False else None
        cc["low"] = np.concatenate([low[:, :3], low[:, 3:4]], axis=1)          # same; handled via _ALL flag below
    return cc


def h3_backheart(c):
    old = B._zch
    B._zch = lambda c_: np.concatenate([c_["rms_b20"][:, :4], c_["rms_b30"][:, :4]], axis=1)
    try:
        return v6.estimate(c, "H3")
    finally:
        B._zch = old


def h3_allmot(c):
    """motion = all 4 sensors: sum of chest power + back power (monkeypatch the [:, :3] restriction)."""
    cc = dict(c); low = c["low"]
    cc["low"] = np.concatenate([low[:, :2], np.sqrt(0.5 * (low[:, 2:3] ** 2 + low[:, 3:4] ** 2)) * np.sign(low[:, 2:3] + low[:, 3:4]), low[:, 3:4]], 1)
    return v6.estimate(cc, "H3")


def run(p):
    c = pickle.load(open(p, "rb"))
    out = {"v4": V.run(c, ["K1_v4"])["K1_v4"], "v5": v5.estimate(c), "B03": B.run_map(c, B.sqi_switch),
           "H2": v6.estimate(c, "H2"), "v6": v6.estimate(c, "H3"),
           "v6_mot_back": v6.estimate(with_motion(c, "back"), "H3"), "v6_mot_all": h3_allmot(c),
           "v6_back_heart": h3_backheart(c)}
    return out


if __name__ == "__main__":
    res = Parallel(n_jobs=6)(delayed(run)(p) for p in PATHS)
    D = {n: pd.concat([r[n] for r in res], ignore_index=True) for n in res[0]}
    out = LAB / "results/tables/new_2026_12"; out.mkdir(parents=True, exist_ok=True)
    for n, d in D.items():
        d.to_csv(out / f"E40_{n}.csv", index=False)
    pd.set_option("display.width", 250)
    E = {n: d.dropna(subset=["ref"]).assign(e=lambda x: (x.hr - x.ref).abs()) for n, d in D.items()}
    print("MAE per file"); print(pd.DataFrame({n: e.groupby("rec_id").e.mean() for n, e in E.items()}).round(2).to_string())
    print("\nMAE per activity"); print(pd.DataFrame({n: e.groupby("activity").e.mean() for n, e in E.items()}).round(2).to_string())
    print("\nALL", {n: round(e.e.mean(), 2) for n, e in E.items()})
    print("\nreliable mode (D<=0.6 & conf>=0.35): MAE @ coverage")
    rel = {}
    for n, e in E.items():
        e = e.assign(rel=(e.D.fillna(0) <= 0.6) & (e.conf >= 0.35))
        rel[n] = {a: f"{g.e[g.rel].mean():.1f}@{g.rel.mean():.0%}" for a, g in list(e.groupby("activity")) + [("ALL", e)]}
    print(pd.DataFrame(rel).to_string())
    print("\nwithin 5 / 10 bpm (v6):", {a: f"{(g.e <= 5).mean():.0%}/{(g.e <= 10).mean():.0%}" for a, g in E["v6"].groupby("activity")})
