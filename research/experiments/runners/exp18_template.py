"""E18: matched-filter evidence (H22). Templates on sensors chest1, chest2, device (z, 20-60 Hz):
  self    : learned from reliable windows of the same RECORDING (any segment); in deployment = learned from the
            user's own earlier calm/walking periods. Fallback to generic if < 20 beats.
  generic : mean of self-templates of OTHER sessions (person-independent template bank).
Score maps are cached; then mixed with the raw-envelope ACF map (lambda) and run through the v1 tracker
(+ optional constant self-calibrated prior = robust variant from E17)."""
import json, pickle, sys
from pathlib import Path
import numpy as np, pandas as pd
from joblib import Parallel, delayed
LAB = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(LAB))
from experiments import sct_lab as X
from src.methods import spectral_tracker as ST
from src.methods import physio_prior as PP
from src.methods import beat_template as BT
from src.evaluation import metrics as M

V1 = json.loads((LAB / "experiments/configs/final_sct.json").read_text())["params"]
V1 = {k: tuple(v) if isinstance(v, list) else v for k, v in V1.items()}
segs = {s.seg_id: s for s in X.segments()}
pres = [p for p in X.load_pre(10)]
CH = [0, 1, 2]
CACHE = LAB / "data/processed/windows/e18_templates.pkl"

def self_template(rec):
    ys, ends, hrs, oks = [], [], [], []
    T = None; snips_ok = False
    best = None
    for p in [q for q in pres if q["rec_id"] == rec]:
        s = segs[p["seg_id"]]
        t, hr1, conf1 = ST.estimate(p, V1)
        D = PP.cadence_dominance(p, V1)
        ok = (conf1 >= 0.4) & (D <= 0.5) & np.isfinite(hr1)
        y = BT.band_z(s)[:, CH]
        y4 = np.concatenate([y, np.full((len(y), 1), np.nan)], 1)
        ends = np.round((p["t"] - s.t[0]) * 500).astype(int)
        Tp, chans = BT.learn_template(y4, ends, hr1, ok)
        if Tp is not None and chans == CH and (best is None or ok.sum() > best[1]):
            best = (Tp, ok.sum())
    return None if best is None else best[0]

if CACHE.exists():
    TEMPL = pickle.load(open(CACHE, "rb"))
else:
    TEMPL = {r: self_template(r) for r in sorted({p["rec_id"] for p in pres})}
    pickle.dump(TEMPL, open(CACHE, "wb"))
print("self templates:", {k: (v is not None) for k, v in TEMPL.items()})
SESS = {p["rec_id"]: p["session"] for p in pres}

def generic_for(rec):
    others = [v for r, v in TEMPL.items() if v is not None and SESS[r] != SESS[rec]]
    # align sign/shift of each template to the first by cross-correlation before averaging
    ref = others[0]; acc = []
    for T in others:
        xc = sum(np.correlate(T[:, c], ref[:, c], "full") for c in range(T.shape[1]))
        sh = int(np.argmax(xc)) - (len(T) - 1)
        acc.append(np.roll(T, -sh, axis=0))
    G = np.mean(acc, 0)
    return G / np.linalg.norm(G)

def maps_for(p):
    s = segs[p["seg_id"]]
    y = BT.band_z(s)[:, CH]
    out = {}
    for kind in ("self", "generic"):
        T = TEMPL.get(p["rec_id"]) if kind == "self" else generic_for(p["rec_id"])
        if T is None:
            T = generic_for(p["rec_id"])
        env = BT.matched_envelope(y, T, [0, 1, 2])
        out[kind] = BT.acf_scores(env, len(p["t"]))
    return p["seg_id"], out

MAPS = dict(Parallel(n_jobs=6)(delayed(maps_for)(p) for p in pres))

def run(kind, lam, prior, bm=1.0, s_p=25):
    rows = []
    for p in pres:
        prm = {**V1, "beta_move": bm}
        F0, has = ST.fuse_acf(p, {**ST.DEFAULT, **prm})
        F = F0 if lam == 0 else (1 - lam) * F0 + lam * MAPS[p["seg_id"]][kind]
        cad = ST.GRID[np.argmax(p["M"], 1)]; gate = (p["motion"] > prm["cad_mot"])[:, None]
        near = np.zeros_like(F, dtype=bool)
        for k in prm["cad_mult"]:
            near |= np.abs(ST.GRID[None, :] - k * cad[:, None]) <= prm["cad_tol"] * k * cad[:, None]
        E = F - prm["cad_pen"] * near * gate
        L = None
        if prior:
            hr1, conf1 = ST.track(E, p["motion"], prm, has)
            # dominance on the mixed map
            on = np.where(near, F, -np.inf).max(1); off = np.where(~near, F, -np.inf).max(1)
            D = np.clip(on, 0, None) / (np.clip(on, 0, None) + np.clip(off, 0, None) + 1e-9); D[p["motion"] <= 0.3] = 0
            mu = 110.0 + PP.personal_offset(hr1, conf1, D, p["motion"], np.full(len(hr1), 110.0))
            L = np.exp(-0.5 * ((ST.GRID[None, :] - mu[:, None]) / s_p) ** 2) + 0.05; L[D <= 0.7] = 1.0
        hr, conf = ST.track(E, p["motion"], prm, has, L)
        rows.append(pd.DataFrame(dict(seg_id=p["seg_id"], rec_id=p["rec_id"], session=p["session"], t=p["t"], hr=np.where(has, hr, np.nan), conf=conf)))
    df = M.attach_reference(pd.concat(rows, ignore_index=True), X.segments(), X.lag())
    return M.report(df[df.rec_id.isin(X.DEV)], ("activity",)), M.report(df[df.rec_id.isin(X.TEST)], ("rec_id",)), df

rows = []
for kind in ("self", "generic"):
    for lam in (0.0, 0.3, 0.5, 0.7, 1.0):
        for prior in (False, True):
            if kind == "generic" and lam == 0: continue
            rd, rt, _ = run(kind, lam, prior)
            r = rd.set_index("activity")["mae"].round(2).to_dict(); tt = rt.set_index("rec_id")["mae"].round(1)
            rows.append(dict(kind=kind, lam=lam, prior=prior, **r, score2=round(X.score2(rd), 2), R05=tt["R05"], R10=tt["R10"]))
            X.log(f"tmpl_{kind}_l{lam}_p{int(prior)}", "E18 matched-filter template evidence", dict(kind=kind, lam=lam, prior=prior), rd, dict(score2=X.score2(rd)))
            print(rows[-1], flush=True)
T = pd.DataFrame(rows).sort_values("score2"); T.to_csv(LAB / "results/tables/e18_template_dev.csv", index=False)
pd.set_option("display.width", 250); print(T.to_string())
