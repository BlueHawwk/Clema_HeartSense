"""E16: person-independent periodicity estimators and their hybrids (no learned components).
Each representation -> per-window z-scored score map (bands 20-60 + 30-80, z axes, mean over valid sensors)
-> gated cadence penalty (z units) -> HMM (v1 dynamics, beta_move). Ensembles = mean of z-maps (= product of
likelihoods). Selection on DEV score2; everything is data-free so DEV is not biased by training."""
import itertools, json, pickle, sys
from pathlib import Path
import numpy as np, pandas as pd
from joblib import Parallel, delayed
LAB = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(LAB))
from experiments import sct_lab as X
from src.methods import spectral_tracker as ST
from src.evaluation import metrics as M

V1 = json.loads((LAB / "experiments/configs/final_sct.json").read_text())["params"]
V1 = {k: tuple(v) if isinstance(v, list) else v for k, v in V1.items()}
pres = X.load_pre(10)
MR = {p["seg_id"]: pickle.load(open(LAB / f"data/processed/windows/{p['seg_id']}_w10_multi.pkl", "rb")) for p in pres}
BSEL = [1, 2]   # 20-60, 30-80 within multirep BANDS_IDX (10-30, 20-60, 30-80)

def zmap(mr, rep, bsel=BSEL):
    if rep == "acf":
        X_ = 0.5 * mr["acf"] + 0.5 * np.maximum(np.nan_to_num(mr["acf2"]), 0) - 0.3 * np.maximum(np.nan_to_num(mr["acfh"]), 0)
        X_ = np.where(np.isnan(mr["acf"]), np.nan, X_)
    else:
        X_ = mr[rep]
    X_ = X_[:, bsel].reshape(len(X_), -1, len(ST.GRID))
    S = np.nanmean(X_, axis=1)                                     # (nw, G)
    has = ~np.isnan(S).all(axis=1)
    S = np.nan_to_num(S)
    S = (S - S.mean(axis=1, keepdims=True)) / (S.std(axis=1, keepdims=True) + 1e-9)
    return S, has

def estimate_map(pre, S, has, beta, pen, beta_move=0.5):
    p = {**V1, "beta": beta, "beta_move": beta_move * beta}
    cad = ST.GRID[np.argmax(pre["M"], axis=1)]
    gate = (pre["motion"] > p["cad_mot"])[:, None]
    near = np.zeros_like(S, dtype=bool)
    for k in p["cad_mult"]:
        near |= np.abs(ST.GRID[None, :] - k * cad[:, None]) <= p["cad_tol"] * k * cad[:, None]
    E = S - pen * near * gate
    hr, conf = ST.track(E, pre["motion"], p, has)
    return np.where(has, hr, np.nan), conf

def run(reps, beta, pen, bm):
    rows = []
    for p in pres:
        maps = [zmap(MR[p["seg_id"]], r) for r in reps]
        S = np.mean([m[0] for m in maps], axis=0); has = np.all([m[1] for m in maps], axis=0)
        hr, conf = estimate_map(p, S, has, beta, pen, bm)
        rows.append(pd.DataFrame(dict(seg_id=p["seg_id"], rec_id=p["rec_id"], session=p["session"], t=p["t"], hr=hr, conf=conf)))
    df = M.attach_reference(pd.concat(rows, ignore_index=True), X.segments(), X.lag())
    return M.report(df[df.rec_id.isin(X.DEV)], ("activity",)), df

REPS = [("acf",), ("yin",), ("amdf",), ("cep",), ("lhs",), ("acf", "yin"), ("acf", "cep"), ("acf", "lhs"),
        ("acf", "yin", "cep"), ("acf", "yin", "cep", "lhs"), ("yin", "cep", "lhs"), ("acf", "amdf", "cep", "lhs", "yin")]
jobs = list(itertools.product(REPS, (0.5, 1.0, 2.0), (1.0, 2.0), (1.0, 0.5)))
res = Parallel(n_jobs=8)(delayed(lambda j: (j, run(*j)[0]))(j) for j in jobs)
rows = []
for (reps, beta, pen, bm), rep in res:
    r = rep.set_index("activity")["mae"].round(2).to_dict()
    rows.append(dict(reps="+".join(reps), beta=beta, pen=pen, bm=bm, **r, score2=round(X.score2(rep), 2)))
T = pd.DataFrame(rows).sort_values("score2"); T.to_csv(LAB / "results/tables/e16_multirep_dev.csv", index=False)
pd.set_option("display.width", 220)
print(T.groupby("reps").head(1).to_string())
best = T.iloc[0]
for _, b in T.groupby("reps").head(1).head(4).iterrows():
    X.log(f"multirep_{b.reps}", "E16 data-free periodicity representations/hybrids", dict(reps=b.reps, beta=b.beta, pen=b.pen, bm=b.bm),
          run(tuple(b.reps.split("+")), b.beta, b.pen, b.bm)[0], dict(score2=b.score2))
