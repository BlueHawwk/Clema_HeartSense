"""E08: extended nested LOSO - window length (6/10/14 s) and cadence-penalty grid edge (pen up to 1.0, tol up to 0.15)."""
import itertools, json, sys
from pathlib import Path
import numpy as np, pandas as pd
from joblib import Parallel, delayed
LAB = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(LAB))
from experiments import sct_lab as X
from src.evaluation import metrics as M

PRES = {w: X.load_pre(w, X.DEV) for w in (6, 10, 14)}
BASE = dict(rep="acf", axes=("z",), emission="exp", sig_rest=1.5, sig_move=3.0, mix=0.01, prior=(90, 30), w2=0.5, wh=0.3)
grid = []
for win, cp, tol, beta, bands in itertools.product((6, 10, 14), (0.5, 0.7, 1.0), (0.1, 0.15), (1.0, 2.0), ((2,), (2, 3))):
    grid.append(({**BASE, "cad_pen": cp, "cad_tol": tol, "beta": beta, "bands": bands}, win))

def run_cfg(i, p, win):
    est = X.run(p, PRES[win]); est["cfg"] = i
    return est

ests = Parallel(n_jobs=8)(delayed(run_cfg)(i, p, w) for i, (p, w) in enumerate(grid))
df = M.attach_reference(pd.concat(ests, ignore_index=True), X.segments(), X.lag())
rows, chosen = [], []
for s in sorted(df.session.unique()):
    tr = df[df.session != s]
    sc = {i: X.score(M.report(g, ("activity",))) for i, g in tr.groupby("cfg")}
    b = min(sc, key=sc.get)
    chosen.append(dict(held_out=s, cfg=b, win=grid[b][1], params=json.dumps(grid[b][0], default=list)))
    rows.append(df[(df.session == s) & (df.cfg == b)])
held = pd.concat(rows)
rep = M.report(held, ("activity",))
print(pd.DataFrame(chosen)[["held_out", "cfg", "win"]].to_string()); print("NESTED LOSO E08:", X.short(rep))
X.log("nested_loso_ext", "E08 nested LOSO incl. window length", {"grid_size": len(grid)}, rep, dict(score=X.score(rep)), split="DEV-nestedLOSO")
tab = []
for i, g in df.groupby("cfg"):
    r = M.report(g, ("activity",)).set_index("activity")["mae"].to_dict()
    p, w = grid[i]
    tab.append(dict(cfg=i, win=w, cad_pen=p["cad_pen"], cad_tol=p["cad_tol"], beta=p["beta"], bands=str(p["bands"]), **r,
                    score=X.score(M.report(g, ("activity",)))))
tab = pd.DataFrame(tab).sort_values("score"); tab.to_csv(LAB / "results/tables/e08_grid_dev.csv", index=False)
print(tab.head(12).round(2).to_string())
print(tab.groupby("win")[["sitting", "standing", "walking", "marching", "walk_fast", "score"]].min().round(2))
held.to_csv(LAB / "results/tables/e08_nested_loso_estimates.csv", index=False)
json.dump(chosen, open(LAB / "results/tables/e08_chosen.json", "w"), indent=1)
