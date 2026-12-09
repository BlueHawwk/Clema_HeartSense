import pickle, sys
from pathlib import Path
from joblib import Parallel, delayed
LAB = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(LAB))
from src.data.loader import load_all
from src.methods.crosscancel import precompute_cc
OUT = LAB / "data/processed/windows"
def job(s):
    p = OUT / f"{s.seg_id}_w10_cc.pkl"
    if not p.exists():
        pickle.dump(precompute_cc(s, causal_fit=True), open(p, "wb"))
    return s.seg_id
segs = [s for s in load_all(12) if s.duration > 12]
print(len(Parallel(n_jobs=6)(delayed(job)(s) for s in segs)), "done")
