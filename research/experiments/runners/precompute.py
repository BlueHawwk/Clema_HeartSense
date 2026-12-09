"""Cache SCT precompute per segment: data/processed/windows/<seg>_w<win>.pkl"""
import pickle, sys, time
from pathlib import Path
from joblib import Parallel, delayed
LAB = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(LAB))
from src.data.loader import load_all
from src.methods import spectral_tracker as ST

OUT = LAB / "data/processed/windows"

def path(seg_id, win):
    return OUT / f"{seg_id}_w{int(win)}.pkl"

def job(seg, win):
    p = path(seg.seg_id, win)
    if not p.exists():
        pre = ST.precompute(seg, win_s=win)
        with open(p, "wb") as f:
            pickle.dump(pre, f)
    return seg.seg_id

def load(win, rec_ids=None):
    out = []
    for p in sorted(OUT.glob(f"*_w{int(win)}.pkl")):
        pre = pickle.load(open(p, "rb"))
        if rec_ids is None or pre["rec_id"] in rec_ids:
            out.append(pre)
    return out

if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    wins = [float(w) for w in sys.argv[1:]] or [10.0]
    segs = load_all(12)
    t0 = time.time()
    for w in wins:
        segs_w = [s for s in segs if s.duration > w + 2]
        Parallel(n_jobs=6)(delayed(job)(s, w) for s in segs_w)
        print("win", w, "done", f"{time.time()-t0:.0f}s", flush=True)
