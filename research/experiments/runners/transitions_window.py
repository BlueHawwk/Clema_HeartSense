"""Iteration 7: shorter evidence windows (6 s, 8 s) instead of / together with the 10 s window of v6, to reduce the
delay during heart-rate transitions. Same v6 SQI switching and pools; windows END at the same times as the 10 s ones.
Adds F6/F8 to data/processed/full/v6_evidence.pkl and prints the selection metrics (R17 reported, not used)."""
import pickle, sys, warnings
from pathlib import Path
import numpy as np, pandas as pd
from joblib import Parallel, delayed
LAB = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(LAB)); sys.path.insert(0, str(LAB / "experiments/runners"))
from src.bench import core as C, algos2 as B
from src.full import common as FC
import transitions_tune as T


def ev_win(c, win):
    cm = dict(c); cm["low"] = c["low"][:, :3]
    mot, Ms = C.motion_feats(cm)
    cad = C.G[np.argmax(Ms, 1)]
    near = np.zeros((len(mot), len(C.G)), bool)
    for m in (0.5, 1, 2):
        near |= np.abs(C.G[None] - m * cad[:, None]) <= 0.1 * m * cad[:, None]
    near &= (mot > 0.3)[:, None]
    out = {}
    for pool in ("z+mf", "z+mf+fb"):
        parts = {"z+mf": [B._zch(c), c["mf"]], "z+mf+fb": [B._zch(c), c["mf"], c["fb"]]}[pool]
        cc = dict(c); cc["_x"] = np.concatenate(parts, axis=1)
        _, has, per = C.channel_maps(cc, ["_x"], win=win)
        q = np.where(near[:, None, :], -np.inf, np.nan_to_num(per, nan=-np.inf)).max(2)
        b = np.argmax(q, 1)
        out[pool] = (np.nan_to_num(per[np.arange(len(per)), b]), has)
    mv = (mot > 0.3)[:, None]
    return np.where(mv, out["z+mf"][0], out["z+mf+fb"][0]).astype(np.float32), out["z+mf"][1] | out["z+mf+fb"][1]


def job(sid):
    warnings.simplefilter("ignore")
    c = FC.Ctx(sid).c
    return sid, {w: ev_win(c, int(w * 50)) for w in (6, 8)}


if __name__ == "__main__":
    E = pickle.load(open(T.CACHE, "rb"))
    if "F6" not in next(iter(E.values())):
        for sid, r in Parallel(n_jobs=10)(delayed(job)(s) for s in E):
            for w, (F, h) in r.items():
                E[sid][f"F{w}"] = F; E[sid][f"has{w}"] = h
        pickle.dump(E, open(T.CACHE, "wb"))
    rows = []
    def variant(name, fn, p=None):
        E2 = {s: {**x, "F": fn(x)} for s, x in E.items()}
        m = T.metrics(T.run(E2, p or {})); rows.append({"variant": name, **{k: round(v, 3) for k, v in m.items()}})
    variant("v6 (10 s)", lambda x: x["F"])
    variant("8 s", lambda x: x["F8"])
    variant("6 s", lambda x: x["F6"])
    variant("mean 10+8", lambda x: 0.5 * x["F"] + 0.5 * x["F8"])
    variant("mean 10+6", lambda x: 0.5 * x["F"] + 0.5 * x["F6"])
    variant("mean 10+8+6", lambda x: (x["F"] + x["F8"] + x["F6"]) / 3)
    for thr in (0.7, 1.0):
        def sw(x, thr=thr, w="F6"):
            from src.full.tracker_tr import boost_from_cp, TR
            b = boost_from_cp(x["fm"], {**TR, "cp": True, "cp_thr": thr, "cp_dur": 10})
            return np.where(b[:, None], x[w], x["F"])
        variant(f"6 s for 10 s after a motion change (thr {thr})", sw)
        variant(f"8 s for 10 s after a motion change (thr {thr})", lambda x, thr=thr: sw(x, thr, "F8"))
    R = pd.DataFrame(rows); print(R.to_string(index=False)); R.to_csv(LAB / "results/tables/full/transitions_window.csv", index=False)
