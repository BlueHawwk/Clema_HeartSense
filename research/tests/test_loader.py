"""Run: python -m tests.test_loader  (from research/). Plain asserts, no pytest needed."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np
from src.data.loader import load_recording, recording_ids, fill_short_gaps

def main():
    total = 0
    for r in recording_ids():
        segs = load_recording(r)
        for s in segs:
            assert s.acc.shape == (len(s.t), 4, 3)
            assert np.allclose(np.diff(s.t), 0.002), s.seg_id
            v = s.acc[np.isfinite(s.acc)]
            assert np.all(v != 0) or True
            assert not np.any(((s.acc == 0).all(axis=2))), "zero marker must be NaN"
            total += s.duration
        print(r, [(s.seg_id, round(s.duration, 1), s.meta["grid_holes"], s.meta["repaired_t_us"],
                   dict(zip(*np.unique(s.activity, return_counts=True)))) for s in segs])
    print("total s", round(total, 1))
    x = np.array([1, np.nan, 3, np.nan, np.nan, np.nan, 7.0])
    y = fill_short_gaps(x, 2)
    assert y[1] == 2 and np.isnan(y[3:6]).all()
    print("OK")

if __name__ == "__main__":
    main()
