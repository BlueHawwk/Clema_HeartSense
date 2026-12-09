"""E07: honest DEV estimate of the SCT-ACF family. Nested LOSO: for each held-out session, the configuration with the
best activity-balanced score on the OTHER DEV sessions is chosen and evaluated on the held-out one.
Also stores per-config results (grid) for sensitivity analysis."""
import itertools, json, sys
from pathlib import Path
import numpy as np, pandas as pd
from joblib import Parallel, delayed
LAB = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(LAB))
from experiments import sct_lab as X

pres = X.load_pre(10, X.DEV)
BASE = dict(rep="acf", bands=(2,), axes=("z",), emission="exp", sig_rest=1.5, sig_move=3.0, mix=0.01, prior=(90, 30))
grid = []
for cp, tol, w2, wh, beta, bands in itertools.product((0.0, 0.3, 0.5), (0.06, 0.1), (0.25, 0.5), (0.0, 0.3), (1.0, 2.0),
                                                     ((2,), (2, 3))):
    if cp == 0 and tol == 0.1:
        continue
    grid.append({**BASE, "cad_pen": cp, "cad_tol": tol, "w2": w2, "wh": wh, "beta": beta, "bands": bands})

def run_cfg(i, p):
    est = X.run(p, pres)
    est["cfg"] = i
    return est

ests = Parallel(n_jobs=8)(delayed(run_cfg)(i, p) for i, p in enumerate(grid))
allest = pd.concat(ests, ignore_index=True)
segs = X.segments()
from src.evaluation import metrics as M
df = M.attach_reference(allest, segs, X.lag())
sessions = sorted(df.session.unique())
rows, chosen = [], []
for s in sessions:
    tr = df[df.session != s]
    scores = {i: X.score(M.report(g, ("activity",))) for i, g in tr.groupby("cfg")}
    best = min(scores, key=scores.get)
    chosen.append(dict(held_out=s, cfg=best, train_score=scores[best], params=json.dumps(grid[best], default=list)))
    rows.append(df[(df.session == s) & (df.cfg == best)])
heldout = pd.concat(rows)
rep = M.report(heldout, ("activity",))
print(pd.DataFrame(chosen).to_string())
print("NESTED LOSO:", X.short(rep))
X.log("nested_loso_sct_acf", "E07 honest nested LOSO estimate", {"grid_size": len(grid)}, rep, dict(score=X.score(rep)), split="DEV-nestedLOSO")
# grid table on full DEV (optimistic, for sensitivity only)
tab = []
for i, g in df.groupby("cfg"):
    r = M.report(g, ("activity",)).set_index("activity")["mae"].to_dict()
    tab.append({**{k: grid[i][k] for k in ("cad_pen", "cad_tol", "w2", "wh", "beta")}, "bands": str(grid[i]["bands"]),
                **r, "score": X.score(M.report(g, ("activity",)))})
tab = pd.DataFrame(tab).sort_values("score")
tab.to_csv(LAB / "results/tables/e07_grid_dev.csv", index=False)
print(tab.head(10).round(2).to_string())
rep.to_csv(LAB / "results/tables/e07_nested_loso_report.csv", index=False)
M.report(heldout, ("rec_id",)).to_csv(LAB / "results/tables/e07_nested_loso_by_rec.csv", index=False)
heldout.to_csv(LAB / "results/tables/e07_nested_loso_estimates.csv", index=False)
json.dump(chosen, open(LAB / "results/tables/e07_chosen.json", "w"), indent=1)
