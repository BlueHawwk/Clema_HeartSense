"""Live window (matplotlib/Tk). Updated 4x per second from the main thread.

Stop with Ctrl+C in the terminal or by closing the window; the session CSV is complete in both cases.
Keys in the window set a manual label written to the session CSV: s sitting, t standing, w walking,
f fast walking, m marching, n none.
"""
from __future__ import annotations

import signal

import numpy as np

from .engine import SENS
from .session import Session
from .sources import Shared

LABEL_KEYS = {"s": "sitting", "t": "standing", "w": "walking", "f": "fast walking", "m": "marching", "n": "none"}
ACT_COLORS = {"sitting": "#3b82f6", "standing": "#a855f7", "walking": "#f59e0b", "fast walking": "#ef4444", "rest": "#6b7280"}
GREEN, AMBER, GREY, RED = "#3ddc84", "#f5a524", "#6b7280", "#ef4444"
BG, PANEL, GRID, FG, DIM = "#111418", "#171b21", "#2a313b", "#e8ecf1", "#8b95a3"
WINDOW_S = 300


def _style(ax):
    ax.set_facecolor(PANEL)
    ax.tick_params(colors=DIM)
    for sp in ax.spines.values():
        sp.set_color("#39414d")
    ax.grid(color=GRID, lw=0.6)


def run(sh: Shared, ses: Session, title: str, snapshot=None):
    import matplotlib
    matplotlib.use("TkAgg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation
    from scipy.signal import butter, sosfiltfilt

    signal.signal(signal.SIGINT, lambda *_: setattr(sh, "stop", True))      # Ctrl+C in the terminal
    plt.rcParams.update({"font.size": 10, "toolbar": "None"})
    for k in [k for k in plt.rcParams if k.startswith("keymap.")]:      # free s/f/... from matplotlib shortcuts
        plt.rcParams[k] = [x for x in plt.rcParams[k] if x not in LABEL_KEYS]
    fig = plt.figure(figsize=(14.5, 8.6), facecolor=BG)
    fig.canvas.manager.set_window_title(f"HeartSense live - {title}")
    gs = fig.add_gridspec(4, 2, height_ratios=[1.6, 0.8, 0.05, 0.7], width_ratios=[1, 2.3], hspace=0.5, wspace=0.12,
                          left=0.03, right=0.985, top=0.95, bottom=0.06)
    axt = fig.add_subplot(gs[0:2, 0]); axt.axis("off")
    axh = fig.add_subplot(gs[0, 1]); axc = fig.add_subplot(gs[1, 1], sharex=axh); axs = fig.add_subplot(gs[3, :])
    for a in (axh, axc, axs):
        _style(a)
    T = axt.transAxes
    t_big = axt.text(0.5, 0.82, "--", ha="center", va="center", fontsize=92, fontweight="bold", color=GREY, transform=T)
    axt.text(0.5, 0.665, "BPM", ha="center", color=DIM, fontsize=13, transform=T)
    t_flag = axt.text(0.5, 0.59, "warming up...", ha="center", color=DIM, fontsize=15, fontweight="bold", transform=T)
    t_act = axt.text(0.5, 0.49, "", ha="center", color=FG, fontsize=17, fontweight="bold", transform=T)
    t_det = axt.text(0.5, 0.41, "", ha="center", color=DIM, fontsize=10, transform=T)
    t_pol = axt.text(0.5, 0.32, "", ha="center", color=FG, fontsize=13, transform=T)
    t_sens = [axt.text(0.12 + 0.25 * i, 0.24, f"● {s}", ha="center", color=GREY, fontsize=10, transform=T)
              for i, s in enumerate(SENS)]
    t_stat = axt.text(0.5, 0.13, "", ha="center", color=DIM, fontsize=10, transform=T)
    t_msg = axt.text(0.0, 0.03, "", ha="left", va="top", color=DIM, fontsize=8, family="monospace", transform=T)

    axh.set_title("Heart rate - last 5 min", color=FG, loc="left")
    axh.set_ylabel("bpm", color=DIM)
    l_all, = axh.plot([], [], color=AMBER, lw=1.2, alpha=0.6, label="estimate (all seconds)")
    l_rel, = axh.plot([], [], ".", color=GREEN, ms=5, label="estimate (reliable)")
    l_pol, = axh.plot([], [], color="#ffffff", lw=2, alpha=0.85, label="Polar strap")
    axh.legend(loc="upper left", facecolor=PANEL, edgecolor="#39414d", labelcolor=FG, fontsize=9)
    plt.setp(axh.get_xticklabels(), visible=False)
    axc.set_title("Steps per minute and activity", color=FG, loc="left")
    axc.set_ylabel("steps/min", color=DIM)
    axc.set_xlabel("time [s]", color=DIM)
    l_steps, = axc.plot([], [], ".", color="#e2e8f0", ms=3)
    for k, (name, col) in enumerate([(a, c) for a, c in ACT_COLORS.items() if a != "rest"]):
        axc.text(0.55 + 0.11 * k, 1.04, f"■ {name}", color=col, fontsize=9, transform=axc.transAxes)
    act_spans = []
    axs.set_title("Heart signal - chest-1 z axis, 20-60 Hz, last 5 s", color=FG, loc="left")
    axs.set_yticks([])
    l_sig, = axs.plot([], [], color="#5fb3ff", lw=0.7)
    sos = butter(4, (20, 60), btype="bandpass", fs=500, output="sos")

    def on_key(ev):
        if ev.key in LABEL_KEYS:
            sh.label = LABEL_KEYS[ev.key]
            sh.msgs.append(f"label: {sh.label}")
    fig.canvas.mpl_connect("key_press_event", on_key)

    def update(_):
        if sh.stop:
            plt.close(fig)
            return []
        n = 0
        while not sh.q.empty() and n < 400:
            rows, pol = sh.q.get()
            ses.feed(rows, pol, sh)
            n += 1
        R = ses.res
        if R:
            r = R[-1]
            hr_ok = np.isfinite(r["hr"])
            col = GREEN if r["reliable"] else (AMBER if hr_ok else GREY)
            t_big.set_text(f"{r['hr']:.0f}" if hr_ok else "--"); t_big.set_color(col)
            t_flag.set_text("RELIABLE" if r["reliable"] else
                            ("uncertain - steps dominate" if r["source"] == "activity" else "uncertain"))
            t_flag.set_color(col)
            steps = f"  ·  {r['steps_per_min']:.0f} steps/min" if np.isfinite(r["steps_per_min"]) else ""
            t_act.set_text(r["activity"] + steps); t_act.set_color(ACT_COLORS.get(r["activity"], FG))
            t_det.set_text(f"confidence {r['conf']:.2f}  ·  motion {r['motion']:.2f} m/s²  ·  "
                           f"tilt {r['tilt_deg']:.0f}°{'' if r['posture_calibrated'] else ' (uncalibrated)'}"
                           f"\nbest channel: {r['best_channel']}")
            for i, ok in enumerate(r["sensors_ok"]):
                t_sens[i].set_color(GREEN if ok else RED)
            t = np.array([x["t_s"] for x in R]); h = np.array([x["hr"] for x in R])
            rel = np.array([x["reliable"] for x in R]); stp = np.array([x["steps_per_min"] for x in R])
            m = t >= t[-1] - WINDOW_S
            l_all.set_data(t[m], h[m]); l_rel.set_data(t[m][rel[m]], h[m][rel[m]])
            l_steps.set_data(t[m], stp[m])
            P = [(a, b) for a, b in ses.polar_hist if a >= t[-1] - WINDOW_S]
            if P:
                l_pol.set_data(*zip(*P))
            x0, x1 = max(0, t[-1] - WINDOW_S), max(60, t[-1] + 5)
            axh.set_xlim(x0, x1)
            vals = np.concatenate([h[m][np.isfinite(h[m])], [p for _, p in P]])
            if len(vals):
                axh.set_ylim(max(35, vals.min() - 15), min(210, vals.max() + 15))
            sv = stp[m][np.isfinite(stp[m])]
            axc.set_ylim(40, max(140, sv.max() + 10) if len(sv) else 140)
            for sp in act_spans:
                sp.remove()
            act_spans.clear()
            acts = [x["activity"] for x in R]
            j = int(np.argmax(m))                              # one shaded span per run of equal activity
            while j < len(R):
                k = j
                while k + 1 < len(R) and acts[k + 1] == acts[j]:
                    k += 1
                act_spans.append(axc.axvspan(t[j] - 0.5, t[k] + 0.5, color=ACT_COLORS.get(acts[j], GREY), alpha=0.25, lw=0))
                j = k + 1
            mae, mae_r, frac, npol = ses.stats()
            pn = ses.polar_hist[-1][1] if ses.polar_hist else None
            t_pol.set_text("" if pn is None else f"Polar strap: {pn:.0f} bpm")
            s = f"time {r['t_s'] / 60:.1f} min  ·  reliable {frac:.0%} of the time"
            if mae is not None and npol > 10:
                s += f"\nerror vs strap: {mae:.1f} bpm (all)" + (f"  ·  {mae_r:.1f} bpm (reliable)" if mae_r is not None else "")
            t_stat.set_text(s)
        else:
            t_flag.set_text(f"warming up... {ses.eng.warmup_left_s:.0f} s" if ses.t_first is not None else "waiting for data...")
        if len(ses.raw_z) > 600:
            x = np.array(ses.raw_z)[-2500:]
            y = sosfiltfilt(sos, x - x.mean())
            l_sig.set_data(np.arange(len(y)) / 500 - len(y) / 500, y)
            lim = np.percentile(np.abs(y), 99.5) * 1.3 + 1e-6
            axs.set_xlim(-5, 0); axs.set_ylim(-lim, lim)
        if snapshot and sh.done and sh.q.empty() and R:
            fig.savefig(snapshot, facecolor=fig.get_facecolor())
            plt.close(fig)
            return []
        t_msg.set_text("\n".join(list(sh.msgs)[-3:]) + (f"\nbad lines: {sh.bad_lines}" if sh.bad_lines else "")
                       + f"\nlabel: {sh.label}   (keys s/t/w/f/m/n)")
        return []

    ani = FuncAnimation(fig, update, interval=250, cache_frame_data=False)  # noqa: F841  (keep a reference)
    plt.show()
    sh.stop = True
