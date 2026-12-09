"""E10: SCT-ACF v1 + physiological prior (H20) and motion-dependent emission sharpness. Nested LOSO on DEV:
prior model trained on training sessions only; hyper-parameters chosen on training sessions."""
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
sessions = sorted({p["session"] for p in pres})
grid = [dict(s_p=sp, beta_move=bm, cad_pen=0.7, pgate=pg) for sp, bm, pg in itertools.product((None, 12, 20, 30), (1.0, 0.5), (0.6, 0.9, 1.2)) if not (sp is None and pg != 0.6)]

def run_cfg(g, model_for):
    rows = []
    for p in pres:
        prm = {**V1, "beta_move": g["beta_move"], "cad_pen": g["cad_pen"]}
        L = None
        if g["s_p"]:
            L, _ = PP.extra_likelihood(model_for(p["session"]), p, g["s_p"], gate=g["pgate"])
        t, hr, conf = ST.estimate(p, prm, L)
        rows.append(pd.DataFrame(dict(seg_id=p["seg_id"], rec_id=p["rec_id"], session=p["session"], t=t, hr=hr, conf=conf)))
    return pd.concat(rows, ignore_index=True)

# outer fold s: prior models must not see s. For inner selection we use, for each training session u, a model trained
# without u AND without s (true nesting).
cache = {}
def model_excl(excl):
    key = tuple(sorted(excl))
    if key not in cache:
        tr = [p for p in pres if p["session"] not in key]
        cache[key] = PP.fit(tr, [REFS[p["seg_id"]] for p in tr])
    return cache[key]

held, chosen = [], []
for s in sessions:
    best, best_sc = None, 1e9
    for gi, g in enumerate(grid):
        est = run_cfg(g, lambda u: model_excl({u, s}))
        df = M.attach_reference(est, X.segments(), X.lag())
        sc = X.score2(M.report(df[df.session != s], ("activity",)))
        if sc < best_sc:
            best, best_sc = gi, sc
    est = run_cfg(grid[best], lambda u: model_excl({u}))
    df = M.attach_reference(est, X.segments(), X.lag())
    held.append(df[df.session == s]); chosen.append(dict(held_out=s, **grid[best], train_score=best_sc))
    print(s, grid[best], round(best_sc, 2), flush=True)
H = pd.concat(held)
rep = M.report(H, ("activity",))
print("E10 NESTED LOSO:", X.short(rep))
X.log("nested_loso_physio_gate", "E10c SCT + gated physio prior, score2 (nested LOSO)", {"grid": grid}, rep, dict(score=X.score(rep), score2=X.score2(rep)), split="DEV-nestedLOSO")
H.to_csv(LAB / "results/tables/e10c_nested_estimates.csv", index=False)
json.dump(chosen, open(LAB / "results/tables/e10c_chosen.json", "w"), indent=1)
