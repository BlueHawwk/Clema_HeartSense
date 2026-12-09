"""E11: physiological prior gated by cadence dominance of the SCG evidence (H20b). Prior model always LOSO.
Reports (a) grid on DEV with LOSO-trained prior, (b) nested LOSO with score2."""
import itertools, json, sys
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(LAB))
from experiments import sct_lab as X
from src.methods import spectral_tracker as ST
from src.methods import physio_prior as PP
from src.evaluation import metrics as M

V1 = json.loads((LAB / "experiments/configs/final_sct.json").read_text())["params"]
V1 = {k: tuple(v) if isinstance(v, list) else v for k, v in V1.items()}
pres = X.load_pre(10, X.DEV)
segs = {s.seg_id: s for s in X.segments()}
def ref(pre):
    s = segs[pre["seg_id"]]
    i = np.clip(np.round((pre["t"] + X.lag() - s.t[0]) * 500).astype(int), 0, len(s.t) - 1)
    return s.polar[i]
REFS = {p["seg_id"]: ref(p) for p in pres}
DOMS = {p["seg_id"]: PP.cadence_dominance(p, V1) for p in pres}
cache = {}
def model_excl(excl):
    key = tuple(sorted(excl))
    if key not in cache:
        tr = [p for p in pres if p["session"] not in key]
        cache[key] = PP.fit(tr, [REFS[p["seg_id"]] for p in tr])
    return cache[key]
grid = [dict(s_p=sp, d_thr=dt, beta_move=bm) for sp, dt, bm in itertools.product((None, 15, 25, 40), (0.4, 0.5, 0.6, 0.7), (1.0, 0.5)) if not (sp is None and dt != 0.4)]

def run_cfg(g, model_for):
    rows = []
    for p in pres:
        L = None
        if g["s_p"]:
            m = model_for(p["session"])
            hss = m.predict(PP.features(p)[PP.FEATS])
            L = np.exp(-0.5 * ((ST.GRID[None, :] - hss[:, None]) / g["s_p"]) ** 2) + 0.05
            L[DOMS[p["seg_id"]] <= g["d_thr"]] = 1.0
        t, hr, conf = ST.estimate(p, {**V1, "beta_move": g["beta_move"]}, L)
        rows.append(pd.DataFrame(dict(seg_id=p["seg_id"], rec_id=p["rec_id"], session=p["session"], t=t, hr=hr, conf=conf)))
    return pd.concat(rows, ignore_index=True)

# dominance diagnostics per activity
dd = M.attach_reference(pd.concat([pd.DataFrame(dict(seg_id=p["seg_id"], rec_id=p["rec_id"], session=p["session"], t=p["t"],
     hr=DOMS[p["seg_id"]], conf=0)) for p in pres], ignore_index=True), X.segments(), X.lag())
print("median cadence dominance per activity:", dd.groupby("activity").hr.median().round(2).to_dict())
rows = []
for g in grid:
    rep = M.report(M.attach_reference(run_cfg(g, lambda u: model_excl({u})), X.segments(), X.lag()), ("activity",))
    rows.append({**g, **rep.set_index("activity")["mae"].round(1).to_dict(), "score2": round(X.score2(rep), 2)})
T = pd.DataFrame(rows); T.to_csv(LAB / "results/tables/e11_grid_dev.csv", index=False); print(T.to_string())
held, chosen = [], []
for s in sorted({p["session"] for p in pres}):
    sc = []
    for gi, g in enumerate(grid):
        df = M.attach_reference(run_cfg(g, lambda u: model_excl({u, s})), X.segments(), X.lag())
        sc.append(X.score2(M.report(df[df.session != s], ("activity",))))
    b = int(np.argmin(sc))
    df = M.attach_reference(run_cfg(grid[b], lambda u: model_excl({u})), X.segments(), X.lag())
    held.append(df[df.session == s]); chosen.append(dict(held_out=s, **grid[b])); print(s, grid[b], flush=True)
H = pd.concat(held); rep = M.report(H, ("activity",))
print("E11 NESTED LOSO:", X.short(rep))
X.log("nested_loso_domgate", "E11 SCT + dominance-gated physio prior (nested LOSO, score2)", {"grid": grid}, rep,
      dict(score=X.score(rep), score2=X.score2(rep)), split="DEV-nestedLOSO")
H.to_csv(LAB / "results/tables/e11_nested_estimates.csv", index=False)
json.dump(chosen, open(LAB / "results/tables/e11_chosen.json", "w"), indent=1)
