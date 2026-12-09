"""Build benchmark feature cache. Generic matched-filter template per recording = mean of self-templates of OTHER
sessions (E18 cache), i.e. never the person's own template."""
import pickle, sys, time
from pathlib import Path
import numpy as np
from joblib import Parallel, delayed
LAB = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(LAB))
from src.data.loader import load_all
from src.bench import features as BF

TEMPL = pickle.load(open(LAB / "data/processed/windows/e18_templates.pkl", "rb"))
SESS = {"R01": "S01", "R02": "S02", "R03": "S03", "R04": "S04", "R05": "S05", "R06": "S06", "R07": "S07", "R08": "S07", "R09": "S07", "R10": "S08", **{f"R{i}": "S09" for i in range(11, 17)}, "R17": "S10"}

def generic_for(rec):
    others = [v for r, v in TEMPL.items() if v is not None and SESS[r] != SESS[rec]]
    ref = others[0]; acc = []
    for T in others:
        xc = sum(np.correlate(T[:, c], ref[:, c], "full") for c in range(3))
        acc.append(np.roll(T, -(int(np.argmax(xc)) - (len(T) - 1)), axis=0))
    G = np.mean(acc, 0); return G / np.linalg.norm(G)

def job(s):
    p = BF.path(s.seg_id)
    if not p.exists():
        pickle.dump(BF.build(s, generic_for(s.rec_id)), open(p, "wb"))
    return s.seg_id

BF.CACHE.mkdir(parents=True, exist_ok=True)
t0 = time.time()
segs = [s for s in load_all(12) if s.duration > 12]
Parallel(n_jobs=5)(delayed(job)(s) for s in segs)
print("built", len(segs), "in", round(time.time() - t0), "s")
