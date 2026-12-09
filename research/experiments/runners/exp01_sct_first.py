"""E01: first SCT run on DEV + Polar-lag fit (frozen afterwards). Q: does the multi-channel spectral tracker beat legacy?"""
import json, sys
from pathlib import Path
import numpy as np
LAB = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(LAB))
from experiments import sct_lab as X
from src.evaluation import metrics as M

pres = X.load_pre(10, X.DEV)
est = X.run({}, pres)
lag, curve = M.best_lag(est, X.segments(), np.arange(-8, 9, 1.0))
print(curve.round(2).T.to_string())
# legacy baseline best lag was -4 s (10 s causal window); fit here on DEV with the default SCT
X.PROTO.write_text(json.dumps({"polar_lag_s": lag, "fitted_on": "DEV", "method": "SCT default, 10 s window",
                               "note": "negative = estimate (window end) is compared with Polar |lag| s earlier"}, indent=1))
for L in (0.0, lag):
    df, rep = X.evaluate(est, L)
    print("lag", L, X.short(rep))
X.log("sct_default", "E01 SCT default vs legacy", {}, X.evaluate(est)[1])
