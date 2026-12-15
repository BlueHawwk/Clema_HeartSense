"""
render_fall.py - video of one simulated fall next to the sensor traces (slow motion).

    python render_fall.py --heading 0 --out fall.mp4          # 0 = forward, 180 = backward, 90 = sideways
    python render_fall.py --heading 180 --solref 0.3 --out fall_soft.mp4

Needs: pip install mujoco matplotlib   and ffmpeg. On a machine without a display use
MUJOCO_GL=egl (Linux) - Windows and Mac need nothing extra.
Red dots = chest sensors (c1, c2, d), blue dot = back sensor (b).
"""
import argparse
import os
import subprocess

os.environ.setdefault("MUJOCO_GL", "egl")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import numpy as np

import sim_fall_mujoco as S


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--heading", type=float, default=0.0, help="push direction in degrees")
    ap.add_argument("--force", type=float, default=300.0)
    ap.add_argument("--solref", type=float, default=0.02, help="contact softness of pelvis, trunk, head, arms, thighs; bigger = the body sinks into the floor")
    ap.add_argument("--buckle", action="store_true", help="knees give way (syncope-like)")
    ap.add_argument("--seed", type=int, default=3)
    ap.add_argument("--slow", type=int, default=4, help="slow-motion factor")
    ap.add_argument("--out", default="fall.mp4")
    ap.add_argument("--still", default=None, help="write one PNG of the lying pose instead of a video")
    a = ap.parse_args()

    rng = np.random.default_rng(a.seed)
    W, H = 640, 480
    frames, times = [], []
    holder = {}
    cam = mujoco.MjvCamera()
    cam.lookat[:] = (0.5, 0, 0.7)
    cam.distance = 4.6
    cam.azimuth = 90
    cam.elevation = -8
    step_every = int(round(S.FS / (30 * a.slow)))      # sim steps per video frame
    t0, t1 = 3.7, 7.2

    def on_step(model, data, i):
        if "r" not in holder:
            holder["r"] = mujoco.Renderer(model, H, W)
        t = i / S.FS
        if t0 <= t <= t1 and i % step_every == 0:
            holder["r"].update_scene(data, camera=cam)
            frames.append(holder["r"].render().copy())
            times.append(t)

    arr, meta = S.simulate(rng, params=dict(
        heading=np.radians(a.heading), force=a.force, soft_solref=a.solref,
        buckle=a.buckle, knee_k=2000.0, hip_k=600.0, waist_k=400.0, scale=1.0, mass_scale=1.0),
        on_step=on_step)
    print("end tilt", meta["end_tilt_deg"], "peak back g", meta["peak_g_b"], "impact t", meta["t_impact_s"])

    if a.still:
        import imageio.v3 as iio
        iio.imwrite(a.still, frames[-1])
        return

    t = np.arange(len(arr)) / S.FS
    nb = np.linalg.norm(arr[:, 9:12], axis=1) / S.G0
    nc = np.linalg.norm(arr[:, 0:3], axis=1) / S.G0
    p = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgba",
                          "-s", "1280x480", "-r", "30", "-i", "-", "-c:v", "libx264", "-preset", "veryfast",
                          "-crf", "23", "-pix_fmt", "yuv420p", a.out], stdin=subprocess.PIPE)
    fig = plt.figure(figsize=(12.8, 4.8), dpi=100)
    axi = fig.add_axes([0, 0, 0.5, 1]); axi.axis("off")
    im = axi.imshow(frames[0])
    ax = fig.add_axes([0.56, 0.17, 0.41, 0.7])
    m = (t >= t0) & (t <= t1)
    ax.plot(t[m], nb[m], color="#2a5bd7", lw=1.2, label="back sensor b (±16 g)")
    ax.plot(t[m], nc[m], color="#d63a2f", lw=1.2, label="chest sensor c1 (±2 g, clips at 3.5)")
    ax.axhline(2.5, color="gray", ls="--", lw=0.8)
    ax.text(t0 + 0.05, 2.7, "impact threshold 2.5 g", color="gray", fontsize=8)
    ax.set_xlim(t0, t1); ax.set_ylim(0, 30)
    ax.set_xlabel("time (s), played %dx slower" % a.slow); ax.set_ylabel("|a| (g)")
    ax.legend(loc="upper right", fontsize=8, frameon=False)
    ax.set_title("simulated sensor output (not calibrated)", fontsize=10)
    cur = ax.axvline(times[0], color="k", lw=1)
    for fr, tt in zip(frames, times):
        im.set_data(fr); cur.set_xdata([tt, tt])
        fig.canvas.draw()
        p.stdin.write(np.asarray(fig.canvas.buffer_rgba()).tobytes())
    p.stdin.close(); p.wait()
    print("wrote", a.out, len(frames), "frames")


if __name__ == "__main__":
    main()
