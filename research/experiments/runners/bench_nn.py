"""E21: neural candidates with leave-one-DAY-out (new-person proxy). DEV days 1,2,3,4,6; TEST: R05 (day5) uses model
trained on all DEV; R10 (day6) uses the model trained WITHOUT day 6."""
import glob, pickle, sys, time
from pathlib import Path
import numpy as np, pandas as pd
LAB = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(LAB))
from src.bench import core as C, nn as NN, algos as A
from src.evaluation import metrics as M
from experiments import sct_lab as X

caches = [pickle.load(open(p, "rb")) for p in sorted(glob.glob(str(LAB / "data/processed/bench/*.pkl")))]
for c in caches:
    c["_mot"] = C.motion_feats(c)
    F0, has, per = C.channel_maps(c, ["rms_b20", "rms_b30"])
    F1, _, _ = C.channel_maps(c, ["mf"])
    c["_v4"] = (0.7 * F0 + 0.3 * F1, has); c["_per"] = (per, F1, c["_mot"][1])
    t = C.win_times(c); i = np.clip(np.round((t - 3 - c["t"][0]) * 50).astype(int), 0, len(c["t"]) - 1)
    c["_ref"] = c["polar"][i].astype(float)
dev = [c for c in caches if c["rec_id"] in C.DEV]
folds = sorted({C.DAY[c["session"]] for c in dev})
plan = [(d, [c for c in dev if C.DAY[c["session"]] != d], [c for c in caches if C.DAY[c["session"]] == d and c["rec_id"] in C.DEV]) for d in folds]
plan.append(("allDEV", dev, [c for c in caches if c["rec_id"] == "R05"]))
plan.append(("noday6", [c for c in dev if C.DAY[c["session"]] != 6], [c for c in caches if c["rec_id"] == "R10"]))
res = {k: [] for k in ("A18_cnn_hmm", "A19_cnn_x_v4", "A20_mlp_acfmaps", "A21_mlp_x_v4", "A18b_cnn_nostretch_hmm")}
t0 = time.time()
for fold, tr, te in plan:
    cnn = NN.train_cnn(tr, epochs=25)
    cnn0 = NN.train_cnn(tr, epochs=25, stretch=None)
    Xs = [NN.acf_feature(c, c["_per"]) for c in tr]
    Ys = []
    for c in tr:
        r = np.nan_to_num(c["_ref"], nan=-1); y = NN.label(np.where(r > 0, r, 100)); y[r <= 0] = 1 / len(C.G); Ys.append(y)
    mlp = NN.train_mlp(Xs, Ys)
    for c in te:
        P = NN.cnn_probs(cnn, c); P0 = NN.cnn_probs(cnn0, c)
        import torch
        with torch.no_grad():
            Q = torch.softmax(mlp(torch.tensor(NN.acf_feature(c, c["_per"]))), 1).numpy()
        F, has = c["_v4"]; mot, Ms = c["_mot"]
        Z = np.zeros_like(F)
        allhas = np.ones(len(F), bool)
        for name, (FF, hh, em) in {"A18_cnn_hmm": (Z, allhas, P), "A18b_cnn_nostretch_hmm": (Z, allhas, P0),
                                   "A19_cnn_x_v4": (F, has, P), "A20_mlp_acfmaps": (Z, allhas, Q), "A21_mlp_x_v4": (F, has, Q)}.items():
            hr, conf, D = C.tail(FF, hh, mot, Ms, emission=em + 1e-3)
            res[name].append(C.frame(c, hr, conf, D))
    print("fold", fold, "done", round(time.time() - t0), "s", flush=True)
rows = []
for n, dfs in res.items():
    df = pd.concat(dfs, ignore_index=True); df.to_csv(LAB / f"results/tables/bench_{n}.csv", index=False)
    row = C.summary(df, n); rows.append(row)
    X.log(f"bench_{n}", "E21 neural candidates, leave-one-day-out", {"algo": n}, M.report(df[df.rec_id.isin(C.DEV)], ("activity",)),
          dict(score2=row["score2"]), split="DEV-LODO")
T = pd.DataFrame(rows)
out = LAB / "results/tables/bench_summary.csv"
old = pd.read_csv(out); T = pd.concat([old[~old.algo.isin(T.algo)], T]).sort_values("score2"); T.to_csv(out, index=False)
pd.set_option("display.width", 250); print(T.to_string(index=False))
