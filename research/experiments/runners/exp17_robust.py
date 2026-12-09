"""E17: person-independent hybrids. (a) v1 ACF score + gamma * YIN score (raw scale); (b) data-free priors under
cadence dominance: 'const' (110 + self-calibrated offset), 'lastgood' (EMA of reliable SCG HR, tau), 'none'."""
import itertools, json, pickle, sys
from pathlib import Path
import numpy as np, pandas as pd
from joblib import Parallel, delayed
LAB = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(LAB))
from experiments import sct_lab as X
from src.methods import spectral_tracker as ST
from src.methods import physio_prior as PP
from src.evaluation import metrics as M

V1 = json.loads((LAB / "experiments/configs/final_sct.json").read_text())["params"]
V1 = {k: tuple(v) if isinstance(v, list) else v for k, v in V1.items()}
pres = X.load_pre(10)
MR = {p["seg_id"]: pickle.load(open(LAB / f"data/processed/windows/{p['seg_id']}_w10_multi.pkl", "rb")) for p in pres}

def yin_extra(pre, gamma):
    if not gamma:
        return None
    y = MR[pre["seg_id"]]["yin"][:, [1, 2]].reshape(len(pre["t"]), -1, len(ST.GRID))
    S = np.nan_to_num(np.nanmean(y, axis=1))
    return np.exp(gamma * (S - S.max(axis=1, keepdims=True)))

def lastgood(hr1, conf1, D, tau, conf_min=0.3, d_max=0.5):
    out = np.full(len(hr1), np.nan); acc = None
    for t in range(len(hr1)):
        out[t] = acc if acc is not None else 100.0
        if np.isfinite(hr1[t]) and conf1[t] >= conf_min and D[t] <= d_max:
            acc = hr1[t] if acc is None else acc + (hr1[t] - acc) / tau
    return out

def run(gamma, prior, s_p, bm, tau):
    rows = []
    for p in pres:
        prm = {**V1, "beta_move": bm}
        L = yin_extra(p, gamma)
        if prior != "none":
            t, hr1, conf1 = ST.estimate(p, prm, L)
            D = PP.cadence_dominance(p, prm)
            if prior == "const":
                hss = np.full(len(hr1), 110.0)
                mu = hss + PP.personal_offset(hr1, conf1, D, p["motion"], hss)
            else:
                mu = lastgood(hr1, conf1, D, tau)
            Lp = np.exp(-0.5 * ((ST.GRID[None, :] - mu[:, None]) / s_p) ** 2) + 0.05
            Lp[D <= 0.7] = 1.0
            L = Lp if L is None else L * Lp
        t, hr, conf = ST.estimate(p, prm, L)
        rows.append(pd.DataFrame(dict(seg_id=p["seg_id"], rec_id=p["rec_id"], session=p["session"], t=t, hr=hr, conf=conf)))
    df = M.attach_reference(pd.concat(rows, ignore_index=True), X.segments(), X.lag())
    return M.report(df[df.rec_id.isin(X.DEV)], ("activity",)), M.report(df[df.rec_id.isin(X.TEST)], ("rec_id",)), df

jobs = [(g, "none", 0, bm, 0) for g in (0, 0.5, 1.0, 2.0) for bm in (1.0, 0.5)]
jobs += [(g, pr, sp, bm, tau) for g in (0, 1.0) for pr in ("const", "lastgood") for sp in (15, 25, 40) for bm in (1.0, 0.5)
         for tau in ((60,) if pr == "lastgood" else (0,))]
jobs += [(0, "lastgood", sp, 0.5, tau) for sp in (15, 25) for tau in (20, 120)]
res = Parallel(n_jobs=8)(delayed(lambda j: (j, run(*j)[:2]))(j) for j in jobs)
rows = []
for (g, pr, sp, bm, tau), (rd, rt) in res:
    r = rd.set_index("activity")["mae"].round(2).to_dict()
    rows.append(dict(gamma=g, prior=pr, s_p=sp, bm=bm, tau=tau, **r, score2=round(X.score2(rd), 2),
                     TEST_R05=round(rt.set_index("rec_id").loc["R05", "mae"], 1), TEST_R10=round(rt.set_index("rec_id").loc["R10", "mae"], 1)))
T = pd.DataFrame(rows).sort_values("score2"); T.to_csv(LAB / "results/tables/e17_robust_dev.csv", index=False)
pd.set_option("display.width", 250); print(T.head(25).to_string())
