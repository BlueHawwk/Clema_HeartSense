"""E41: R11-R16 extras - old legacy algorithm (v3_default_c2, as displayed), v6 without the 110 bpm prior,
v6 cold start (150 s slices), back vs chest cadence agreement, per-file plot."""
import glob, pickle, sys
from pathlib import Path
import numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from joblib import Parallel, delayed
LAB = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(LAB))
from src.bench import core as C, v6
from src.data.loader import load_recording
import experiments.runners.run_legacy as RL
import experiments.runners.verify_candidates as V
NEW = [f"R{i}" for i in range(11, 17)]
OUT = LAB / "results/tables/new_2026_12"


def legacy(r):
    s = load_recording(r)[0]
    df = pd.DataFrame(RL.run_segment(s, "v3_default_c2"))
    i = np.clip(np.round((df.t - 3.0) / 0.002).astype(int), 0, len(s.polar) - 1)
    j = np.clip(np.round(df.t / 0.002).astype(int), 0, len(s.polar) - 1)
    df["ref"] = s.polar[i]; df["activity"] = s.activity[j]; df["hr"] = df.hr_display
    return df


def noprior_and_cold(p):
    c = pickle.load(open(p, "rb"))
    F, has, motv = v6.evidence(c, "H3")
    hr, conf, D = C.tail(F, has, *motv, prior=False)
    a = C.frame(c, np.where(has, hr, np.nan), conf, D)
    cold = []
    for st in range(0, max(1, len(c["t"]) - 150 * 50), 45 * 50):
        cs = V.slice_cache(c, st, st + 150 * 50)
        if len(cs["t"]) < 150 * 50:
            continue
        df = v6.estimate(cs, "H3"); df["since"] = df.t - cs["t"][0]; cold.append(df)
    # cadence: chest vs back
    cm = dict(c); cm["low"] = c["low"][:, :3]; mc, Mc = C.motion_feats(cm)
    cb = dict(c); cb["low"] = c["low"][:, 3:4]; mb, Mb = C.motion_feats(cb)
    cad = pd.DataFrame(dict(rec_id=c["rec_id"], mot_chest=mc, mot_back=mb, cad_chest=C.G[Mc.argmax(1)], cad_back=C.G[Mb.argmax(1)]))
    return a, pd.concat(cold), cad


if __name__ == "__main__":
    L = pd.concat(Parallel(n_jobs=6)(delayed(legacy)(r) for r in NEW), ignore_index=True)
    L.to_csv(OUT / "E41_legacy.csv", index=False)
    paths = sorted(p for p in glob.glob(str(LAB / "data/processed/bench/*.pkl")) if Path(p).stem[:3] in NEW)
    R = Parallel(n_jobs=6)(delayed(noprior_and_cold)(p) for p in paths)
    NP = pd.concat([r[0] for r in R]); CO = pd.concat([r[1] for r in R]); CA = pd.concat([r[2] for r in R])
    V6 = pd.read_csv(OUT / "E40_v6.csv")
    E = {"old (legacy)": L, "v6": V6, "v6 no prior": NP}
    E = {n: d.dropna(subset=["ref"]).assign(e=lambda x: (x.hr - x.ref).abs()) for n, d in E.items()}
    pd.set_option("display.width", 250)
    print(pd.DataFrame({n: e.groupby("rec_id").e.mean() for n, e in E.items()}).round(2).to_string())
    print(pd.DataFrame({n: e.groupby("activity").e.mean() for n, e in E.items()}).round(2).to_string())
    print("legacy None share:", round(L.hr.isna().mean(), 3), " ALL:", {n: round(e.e.mean(), 2) for n, e in E.items()})
    co = CO.dropna(subset=["ref"]).assign(e=lambda x: (x.hr - x.ref).abs(), b=lambda x: pd.cut(x.since, [0, 30, 60, 90, 120, 151]))
    print("cold start MAE by time since start:", co.groupby("b", observed=True).e.mean().round(2).to_dict())
    mv = CA[CA.mot_chest > 0.3]
    print("cadence chest vs back (moving windows): |diff|<=3 bpm", f"{(abs(mv.cad_chest - mv.cad_back) <= 3).mean():.0%}",
          " median cadence chest/back", mv.cad_chest.median(), mv.cad_back.median())
    print("motion level corr chest/back", round(np.corrcoef(CA.mot_chest, CA.mot_back)[0, 1], 3))
    fig, ax = plt.subplots(6, 1, figsize=(15, 18))
    for k, r in enumerate(NEW):
        v = V6[V6.rec_id == r]; l = L[L.rec_id == r]
        ax[k].plot(v.t, v.ref, "k", lw=2, label="Polar"); ax[k].plot(v.t, v.hr, "C1", label="v6")
        ax[k].plot(l.t, l.hr, "C0", alpha=.5, lw=.8, label="old (legacy)")
        c = CA[CA.rec_id == r]; ax[k].plot(v.t.to_numpy()[:len(c)], np.where(c.mot_chest > .3, c.cad_chest, np.nan), "g.", ms=2, label="cadence")
        ax[k].set_title(f"{r}  v6 MAE {(v.hr - v.ref).abs().mean():.2f}"); ax[k].legend(fontsize=8, loc="upper left"); ax[k].set_ylim(40, 180); ax[k].grid(alpha=.3)
    plt.tight_layout(); plt.savefig(LAB / "results/figures/new_2026_12/v6_vs_polar.png", dpi=70)
