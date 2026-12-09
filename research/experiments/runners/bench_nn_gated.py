"""E30: v6 + CNN (BeliefPPG-style) only where DSP is unreliable (cadence dominance D > d), leave-one-day-out.
CNN probs saved per segment (results/tables/cnn_probs/*.npy)."""
import glob, pickle, sys, time
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(LAB))
from src.bench import core as C, nn as NN, v6
from src.evaluation import metrics as M
from experiments import sct_lab as X

out_dir = LAB / "results/tables/cnn_probs"; out_dir.mkdir(exist_ok=True)
caches = [pickle.load(open(p, "rb")) for p in sorted(glob.glob(str(LAB / "data/processed/bench/*.pkl")))]
for c in caches:
    c["_ref"] = None
dev = [c for c in caches if c["rec_id"] in C.DEV]
plan = [(d, [c for c in dev if C.DAY[c["session"]] != d], [c for c in caches if C.DAY[c["session"]] == d and c["rec_id"] in C.DEV]) for d in sorted({C.DAY[c["session"]] for c in dev})]
plan += [("allDEV", dev, [c for c in caches if c["rec_id"] == "R05"]), ("noday6", [c for c in dev if C.DAY[c["session"]] != 6], [c for c in caches if c["rec_id"] == "R10"])]
t0 = time.time()
P = {}
for fold, tr, te in plan:
    m = NN.train_cnn(tr, epochs=25)
    for c in te:
        P[c["seg_id"]] = NN.cnn_probs(m, c); np.save(out_dir / f"{c['seg_id']}.npy", P[c["seg_id"]])
    print("fold", fold, round(time.time() - t0), "s", flush=True)
rows = []
for d_thr in (0.5, 0.7, 0.85):
    for gamma in (0.5, 1.0):
        dfs = []
        for c in caches:
            F, has, motv = v6.evidence(c, "H3")
            hr0, conf0, D = C.tail(F, has, *motv)
            em = np.ones_like(F)
            gate = D > d_thr
            em[gate] = (P[c["seg_id"]][gate] + 1e-3) ** gamma
            hr, conf, D2 = C.tail(F, has, *motv, emission=em)
            dfs.append(C.frame(c, np.where(has, hr, np.nan), conf, D))
        df = pd.concat(dfs, ignore_index=True); n = f"E30_v6+cnn_gate{d_thr}_g{gamma}"
        df.to_csv(LAB / f"results/tables/bench_{n}.csv", index=False)
        s = C.summary(df, n); rows.append(s)
        X.log(n, "E30 v6 + CNN gated by cadence dominance (LODO)", dict(d=d_thr, gamma=gamma), M.report(df[df.rec_id.isin(C.DEV)], ("activity",)), dict(score2=s["score2"]), split="DEV-LODO")
rows.append(C.summary(pd.read_csv(LAB / "results/tables/verify_H3.csv"), "v6"))
pd.set_option("display.width", 260); print(pd.DataFrame(rows).sort_values("score2").to_string(index=False))
