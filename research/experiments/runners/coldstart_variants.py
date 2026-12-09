import sys
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(LAB))
import experiments.runners.coldstart as CS
from joblib import Parallel, delayed
from experiments import sct_lab as X
# safety: are stuck readings flagged unreliable? (default config)
segs = [s for s in X.segments() if s.duration > 160]
res = Parallel(n_jobs=8)(delayed(CS.runs_for)(s, {}) for s in segs)
d = pd.DataFrame([r for rr in res for r in rr]).dropna(subset=["ref"]); d["e"] = (d.hr - d.ref).abs()
late = d[d.dt > 90]
print("seconds after 90 s with error >10 bpm: share flagged reliable =", round(late[late.e > 10].rel.mean(), 3),
      "| error<=5 share flagged reliable =", round(late[late.e <= 5].rel.mean(), 3))
print(late.assign(bad=late.e > 10).groupby("act").apply(lambda g: pd.Series(dict(bad=round(g.bad.mean(), 2),
      bad_and_reliable=round((g.bad & g.rel).mean(), 3)))).to_string())
for kw, lab in (({"mix_move": 0.03}, "mix_move 0.03"), ({"mix_move": 0.06}, "mix_move 0.06"),
                ({"mix_move": 0.03, "prior": (100.0, 40.0)}, "mix_move 0.03 + prior N(100,40)")):
    CS.evaluate(kw, lab)
