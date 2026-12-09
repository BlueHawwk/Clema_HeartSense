"""Figure of a saved session: heart rate (estimate, reliable seconds, Polar strap), steps per minute, activity.

  python plot_session.py sessions/session_20261207_211142.csv            -> saves session_..._plot.png next to it
  python plot_session.py sessions/session_20261207_211142.csv --show     -> opens an interactive window
  python plot_session.py a.csv b.csv -o figures/                          -> several sessions into one folder
  python plot_session.py a.csv -o report/figure.png                       -> one session to a given file
"""
from __future__ import annotations

import argparse
from pathlib import Path

from heartsense_live.plotting import plot_session


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv", nargs="+", type=Path, help="session CSV file(s) written by live_hr.py")
    ap.add_argument("-o", "--out", type=Path, help="output folder, or a .png/.pdf/.svg file for a single CSV (default: next to each CSV)")
    ap.add_argument("--show", action="store_true", help="show the figure instead of saving a PNG")
    ap.add_argument("--title", help="figure title (default: file name)")
    a = ap.parse_args(argv)
    for p in a.csv:
        out = None
        if not a.show:
            if a.out is not None and a.out.suffix.lower() in (".png", ".pdf", ".svg"):
                if len(a.csv) > 1:
                    ap.error("-o FILE works with one CSV; give a folder for several")
                out = a.out
            else:
                out = (a.out or p.parent) / f"{p.stem}_plot.png"
            out.parent.mkdir(parents=True, exist_ok=True)
        st = plot_session(p, out, a.title)
        line = f"{p.name}: {st['duration_min']:.1f} min, reliable {st['reliable_share']:.0%}"
        if "mae" in st:
            line += f", error vs strap {st['mae']:.1f} bpm (reliable {st['mae_reliable']:.1f})"
            line += "  |  " + ", ".join(f"{k} {v[0]:.1f} ({v[1]} s)" for k, v in st["per_activity"].items())
        print(line + (f"\n  -> {out}" if out else ""))


if __name__ == "__main__":
    main()
