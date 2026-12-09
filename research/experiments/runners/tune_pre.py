import glob, pickle, sys, time
from pathlib import Path
from joblib import Parallel, delayed
LAB = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(LAB))
from src.bench import tune as T
T.PRE.mkdir(parents=True, exist_ok=True)
def job(p):
    c = pickle.load(open(p, "rb")); o = T.PRE / Path(p).name
    if not o.exists():
        pickle.dump(T.precompute(c), open(o, "wb"))
t0 = time.time()
Parallel(n_jobs=5)(delayed(job)(p) for p in sorted(glob.glob(str(LAB / "data/processed/bench/*.pkl"))))
print("done", round(time.time() - t0), "s")
