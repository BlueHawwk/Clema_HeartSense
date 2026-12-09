import pickle, sys, time
from pathlib import Path
from joblib import Parallel, delayed
LAB = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(LAB))
from src.data.loader import load_all
from src.methods.multirep import precompute_multi
OUT = LAB / "data/processed/windows"
def job(s):
    p = OUT / f"{s.seg_id}_w10_multi.pkl"
    if not p.exists():
        pickle.dump(precompute_multi(s), open(p, "wb"))
    return s.seg_id
t0 = time.time()
segs = [s for s in load_all(12) if s.duration > 12]
Parallel(n_jobs=6)(delayed(job)(s) for s in segs); print("done", round(time.time() - t0), "s")
