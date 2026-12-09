"""H20 probe: how much does accelerometer intensity alone predict HR? (LOSO, causal features; NOT an SCG measurement)"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor
LAB = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(LAB))
from experiments import sct_lab as X
from src.methods import spectral_tracker as ST
from src.evaluation import metrics as M

def ema(x, tau):
    a = 1.0 / tau; y = np.empty_like(x); acc = x[0]
    for i, v in enumerate(x):
        acc += a * (v - acc); y[i] = acc
    return y

def feats(pre):
    mot = pre["motion"]; cad = ST.GRID[np.argmax(pre["M"], 1)] * (mot > 0.3)
    d = dict(m=mot, logm=np.log(mot + 0.02), cad=cad)
    for tau in (15, 30, 60, 120, 300):
        d[f"m{tau}"] = ema(mot, tau); d[f"lm{tau}"] = np.log(ema(mot, tau) + 0.02); d[f"c{tau}"] = ema(cad, tau)
    return pd.DataFrame(d)

pres = X.load_pre(10, X.DEV)
rows = []
for p in pres:
    f = feats(p); f["seg_id"], f["rec_id"], f["session"], f["t"] = p["seg_id"], p["rec_id"], p["session"], p["t"]
    rows.append(f)
D = M.attach_reference(pd.concat(rows, ignore_index=True).assign(hr=np.nan, conf=np.nan), X.segments(), X.lag())
D = D.dropna(subset=["ref"])
FE = [c for c in D.columns if c.startswith(("m", "lm", "c", "logm")) and c not in ("conf",)]
for name, mk in (("ridge", lambda: Ridge(1.0)), ("gbm", lambda: HistGradientBoostingRegressor(max_iter=150, max_depth=3, learning_rate=0.05))):
    out = []
    for s in sorted(D.session.unique()):
        tr, te = D[D.session != s], D[D.session == s]
        m = mk().fit(tr[FE], tr["ref"])
        out.append(te.assign(hr=m.predict(te[FE])))
    o = pd.concat(out)
    print(name, X.short(M.report(o, ("activity",))))
