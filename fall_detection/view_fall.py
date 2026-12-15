"""
view_fall.py - watch a simulated fall live in an interactive 3D window (rotate, zoom with the mouse).

    pip install mujoco
    python view_fall.py                      # forward fall, 4x slow motion
    python view_fall.py --heading 180 --buckle --slow 8

Mouse: left drag = rotate, right drag = move, wheel = zoom. Close the window to stop.
Windows and Linux: run with plain python. macOS: run with `mjpython view_fall.py` instead.
Runs the same simulation as sim_fall_mujoco.py (same sensors, push, parameters).
"""
import argparse
import time

import mujoco
import mujoco.viewer
import numpy as np

import sim_fall_mujoco as S


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--heading", type=float, default=0.0, help="push direction in degrees: 0 forward, 180 backward, 90 sideways")
    ap.add_argument("--force", type=float, default=300.0)
    ap.add_argument("--buckle", action="store_true", help="knees give way")
    ap.add_argument("--slow", type=float, default=4.0, help="slow-motion factor")
    ap.add_argument("--seed", type=int, default=3)
    a = ap.parse_args()

    state = {"v": None, "t0": None}

    def on_step(model, data, i):
        if state["v"] is None:
            state["v"] = mujoco.viewer.launch_passive(model, data)
            v = state["v"]
            v.cam.lookat[:] = (0.5, 0, 0.7)
            v.cam.distance = 4.6
            v.cam.azimuth = 90
            v.cam.elevation = -8
            state["t0"] = time.time()
        v = state["v"]
        if not v.is_running():
            raise SystemExit
        if i % 4 == 0:                                     # ~125 frames per simulated second
            wall = (i * S.DT) * a.slow
            delay = wall - (time.time() - state["t0"])
            if delay > 0:
                time.sleep(delay)
            v.sync()

    rng = np.random.default_rng(a.seed)
    S.simulate(rng, params=dict(heading=np.radians(a.heading), force=a.force, buckle=a.buckle,
                                soft_solref=0.02, knee_k=2000.0, hip_k=600.0, waist_k=400.0,
                                scale=1.0, mass_scale=1.0), on_step=on_step)
    print("Fall finished. Rotate the view; close the window to quit.")
    v = state["v"]
    while v is not None and v.is_running():
        time.sleep(0.05)


if __name__ == "__main__":
    main()
