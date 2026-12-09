"""Iteration 6 follow-up: motion-gated fusion of v6 evidence with the cepstral evidence of f18c (Zhu 2014 cepstrum
fusion applied to the chest envelope), which was the best variant on fast walking in the full benchmark.

  F = F_v6                                  when mot <= m_thr
  F = (1 - a) F_v6 + a C_cep                when mot >  m_thr            -> unchanged v6 decision tail

(m_thr, a) are chosen on the DEV recordings only (R01-R04, R06-R09) by score2; the chosen setting is then evaluated on
TEST (R05, R10), NEW (R11-R16) and LIVE (R17) with a block bootstrap against v6. v6 itself is not modified.
  python -I experiments/runners/fusion_v6_cepstrum.py
Outputs: results/tables/full/fusion_grid_dev.csv, fusion_eval.csv, frames/F31_v6_cepstrum_gated__tail.csv
"""
import itertools, pickle, sys
from pathlib import Path
import numpy as np, pandas as pd
from joblib import Parallel, delayed
LAB = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(LAB))
sys.path.insert(0, str(LAB / "experiments/runners"))
from src.bench import core as C, v6
from src.full import common as FC, f18_cepstrum
import full_report as FR

OUT = LAB / "results/tables/full"
CACHE = LAB / "data/processed/full/fusion_cache.pkl"
ACTS = FR.ACTS


def evid(seg_id):
    ctx = FC.Ctx(seg_id)
    F, has, _ = v6.evidence(ctx.c, "H3")
    r = f18_cepstrum.run(ctx, source="env")
    return seg_id, dict(c=ctx.c, F=F, has=has, Cc=r.evidence, hc=r.has, mot=ctx.mot, Ms=ctx.Ms)


def frame_for(d, m_thr, a):
    gate = (d["mot"] > m_thr) & d["hc"]
    F = np.where(gate[:, None], (1 - a) * d["F"] + a * d["Cc"], d["F"])
    hr, conf, D = C.tail(F, d["has"], d["mot"], d["Ms"])
    return C.frame(d["c"], np.where(d["has"], hr, np.nan), conf, D)


def score(fr):
    x = fr.dropna(subset=["ref"]); x = x[x.rec_id.isin(C.DEV)]
    e = (x.hr - x.ref).abs()
    per = [e[x.activity == a].mean() for a in ACTS]
    return 0.5 * np.nanmean(per) + 0.5 * np.nanmax(per), per


if __name__ == "__main__":
    if CACHE.exists():
        E = pickle.load(open(CACHE, "rb"))
    else:
        E = dict(Parallel(n_jobs=10)(delayed(evid)(s) for s in FC.segment_ids()))
        CACHE.parent.mkdir(parents=True, exist_ok=True); pickle.dump(E, open(CACHE, "wb"))
    mot = np.concatenate([d["mot"] for d in E.values()])
    act = np.concatenate([np.asarray(C.frame(d["c"], np.zeros(len(d["mot"])), np.zeros(len(d["mot"]))).activity) for d in E.values()])
    print("motion intensity by activity (median):",
          {a: round(float(np.median(mot[act == a])), 2) for a in ACTS + ["stand_sit"] if (act == a).any()})
    dev = [s for s, d in E.items() if d["c"]["rec_id"] in C.DEV]
    grid = list(itertools.product([0.3, 0.6, 1.0, 1.5, 2.0, 3.0], [0.25, 0.5, 0.75, 1.0]))
    rows = []
    base = pd.concat([frame_for(E[s], np.inf, 0) for s in dev])
    s0, p0 = score(base)
    rows.append(dict(m_thr="off", a=0, score2=round(s0, 3), **{a: round(v, 2) for a, v in zip(ACTS, p0)}))
    for m_thr, a in grid:
        fr = pd.concat(Parallel(n_jobs=10)(delayed(frame_for)(E[s], m_thr, a) for s in dev))
        sc, per = score(fr)
        rows.append(dict(m_thr=m_thr, a=a, score2=round(sc, 3), **{k: round(v, 2) for k, v in zip(ACTS, per)}))
    G = pd.DataFrame(rows).sort_values("score2")
    G.to_csv(OUT / "fusion_grid_dev.csv", index=False)
    print(G.head(12).to_string(index=False))
    best = G.iloc[0]
    m_thr, a = float(best.m_thr), float(best.a)
    print(f"chosen on DEV: m_thr={m_thr}, a={a}")
    fr = pd.concat(Parallel(n_jobs=10)(delayed(frame_for)(E[s], m_thr, a) for s in E))
    name = "F31_v6_cepstrum_gated__tail"
    fr.to_csv(OUT / "frames" / f"{name}.csv", index=False)
    base = FR.load("v6_H3__tail"); cand = FR.load(name)
    rng = np.random.default_rng(0)
    res = []
    for g, recs in {"DEV": C.DEV, "TEST": C.TEST, "NEW": FR.GROUPS["NEW"], "LIVE": FR.GROUPS["LIVE"]}.items():
        b = base[base.rec_id.isin(recs)]; c = cand[cand.rec_id.isin(recs)]
        md, lo, hi = FR.boot(b, c, rng)
        r = dict(group=g, v6=round(b.e.mean(), 2), fused=round(c.e.mean(), 2), diff=f"{md:+.2f} [{lo:+.2f};{hi:+.2f}]")
        for ac in ACTS:
            r[f"{ac}_v6"] = round(b[b.activity == ac].e.mean(), 2); r[f"{ac}_fused"] = round(c[c.activity == ac].e.mean(), 2)
        res.append(r)
    R = pd.DataFrame(res); R.to_csv(OUT / "fusion_eval.csv", index=False)
    pd.set_option("display.width", 250)
    print(R.to_string(index=False))
