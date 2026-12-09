"""Static report figure of a saved session CSV (see session.py for the columns)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .display import ACT_COLORS
from .session import POLAR_LAG_S

ACT_ORDER = ["sitting", "standing", "walking", "fast walking", "rest"]


def _runs(values):
    """[(start_index, end_index, value)] of consecutive equal values."""
    out, j = [], 0
    for i in range(1, len(values) + 1):
        if i == len(values) or values[i] != values[j]:
            out.append((j, i - 1, values[j]))
            j = i
    return out


def session_stats(d: pd.DataFrame) -> dict:
    s = dict(duration_min=(d.time_s.iloc[-1] - d.time_s.iloc[0]) / 60 if len(d) else 0.0,
             reliable_share=float(d.reliable.mean()) if len(d) else np.nan)
    if d.polar_bpm.notna().sum() > 10:
        ref = np.interp(d.time_s - POLAR_LAG_S, d.time_s, d.polar_bpm.ffill().bfill())
        e = (d.hr_bpm - ref).abs()
        s.update(mae=float(e.mean()), mae_reliable=float(e[d.reliable == 1].mean()), within5=float((e <= 5).mean()))
        s["per_activity"] = {a: (float(e[d.activity == a].mean()), int((d.activity == a).sum())) for a in ACT_ORDER
                             if (d.activity == a).any()}
    return s


def plot_session(csv_path: Path, out_path: Path | None = None, title: str | None = None, dpi: int = 130):
    import matplotlib
    if out_path is not None:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    d = pd.read_csv(csv_path)
    t = d.time_s.to_numpy() / 60.0
    st = session_stats(d)
    fig, (ah, ac, aa) = plt.subplots(3, 1, figsize=(14, 8.5), sharex=True, gridspec_kw=dict(height_ratios=[3, 1.3, 0.35]))
    fig.subplots_adjust(left=0.06, right=0.985, top=0.9, bottom=0.13, hspace=0.12)
    for (i, j, a) in _runs(list(d.activity)):
        for ax in (ah, ac):
            ax.axvspan(t[i] - 1 / 120, t[j] + 1 / 120, color=ACT_COLORS.get(a, "#999999"), alpha=0.10, lw=0)
        aa.axvspan(t[i] - 1 / 120, t[j] + 1 / 120, color=ACT_COLORS.get(a, "#999999"), lw=0)
    if d.polar_bpm.notna().any():
        ah.plot(t, d.polar_bpm, color="black", lw=2.0, label="Polar strap (reference)")
    ah.plot(t, d.hr_bpm, color="#f59e0b", lw=1.0, alpha=0.7, label="estimate, all seconds")
    rel = d.reliable == 1
    ah.plot(t[rel], d.hr_bpm[rel], ".", color="#16a34a", ms=3.5, label="estimate, reliable")
    ah.set_ylabel("heart rate [bpm]")
    ah.grid(alpha=0.3)
    ah.legend(loc="upper left", fontsize=9, ncol=3)
    mv = d.steps_per_min.notna()
    ac.plot(t[mv], d.steps_per_min[mv], ".", color="#334155", ms=3)
    ac.set_ylabel("steps / min")
    ac.grid(alpha=0.3)
    aa.set_yticks([])
    aa.set_xlabel("time [min]")
    aa.set_ylabel("activity", rotation=0, ha="right", va="center")
    present = [a for a in ACT_ORDER if (d.activity == a).any()]
    aa.legend(handles=[Patch(color=ACT_COLORS[a], label=a) for a in present], loc="upper center",
              bbox_to_anchor=(0.5, -1.25), ncol=len(present), fontsize=9, frameon=False)
    head = title or Path(csv_path).stem
    sub = f"{st['duration_min']:.1f} min  |  reliable {st['reliable_share']:.0%} of the time"
    if "mae" in st:
        sub += (f"  |  mean error vs strap {st['mae']:.1f} bpm (reliable {st['mae_reliable']:.1f})"
                f"  |  within 5 bpm {st['within5']:.0%}")
    fig.suptitle(f"{head}\n{sub}", fontsize=12)
    if out_path is not None:
        fig.savefig(out_path, dpi=dpi)
        plt.close(fig)
    else:
        plt.show()
    return st
