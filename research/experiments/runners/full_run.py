"""Run full implementations (src/full/fNN_*.py) on every segment R01-R17.

  python -I experiments/runners/full_run.py f00_v6 f01_autogram ...      (default: all modules)
Writes results/tables/full/frames/<variant>__native.csv and __tail.csv (per-second estimates, standard format) and
results/tables/full/runtime.csv. Summaries: experiments/runners/full_report.py.
"""
import importlib, sys, time, traceback
from pathlib import Path
import pandas as pd
from joblib import Parallel, delayed
LAB = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(LAB))
from src.full import common as FC

OUT = LAB / "results/tables/full/frames"


def job(seg_id, mods):
    ctx = FC.Ctx(seg_id)
    out = {}
    for m in mods:
        M = importlib.import_module(f"src.full.{m}")
        for name, fn in M.VARIANTS.items():
            t0 = time.perf_counter()
            try:
                nat, tail = FC.frames(ctx, fn(ctx))
                err = ""
            except Exception:                                   # noqa: BLE001
                nat = tail = None; err = traceback.format_exc(limit=3)
            out[name] = (nat, tail, time.perf_counter() - t0, len(ctx.seg.t) / FC.FS, err)
    return out


if __name__ == "__main__":
    mods = sys.argv[1:] or sorted(p.stem for p in (LAB / "src/full").glob("f[0-9][0-9]_*.py"))
    OUT.mkdir(parents=True, exist_ok=True)
    segs = FC.segment_ids()
    t0 = time.time()
    res = Parallel(n_jobs=10, verbose=0)(delayed(job)(s, mods) for s in segs)
    rt = []
    for name in res[0]:
        errs = [r[name][4] for r in res if r[name][4]]
        if errs:
            print(f"!! {name}: {len(errs)} segment errors\n{errs[0]}")
        for mode, k in (("native", 0), ("tail", 1)):
            fr = [r[name][k] for r in res if r[name][k] is not None]
            if fr:
                pd.concat(fr, ignore_index=True).to_csv(OUT / f"{name}__{mode}.csv", index=False)
        cpu = sum(r[name][2] for r in res); dur = sum(r[name][3] for r in res)
        rt.append(dict(variant=name, cpu_s=round(cpu, 1), ms_per_signal_s=round(1000 * cpu / dur, 2), errors=len(errs)))
    p = LAB / "results/tables/full/runtime.csv"
    R = pd.DataFrame(rt)
    if p.exists():
        old = pd.read_csv(p); R = pd.concat([old[~old.variant.isin(R.variant)], R])
    R.to_csv(p, index=False)
    print(pd.DataFrame(rt).to_string(index=False), f"\n{len(segs)} segments in {time.time() - t0:.0f} s")
