"""Activity, step rate and posture from the chest accelerometers (person-independent, no training).

Called once per second by the engine with the last 10 s of data:
  motion   RMS of |a| band-passed 0.7-4 Hz (chest sensors), m/s^2
  Ms       normalised power spectrum of that signal on the 40-200 /min grid (peak = step rhythm)
  gravity  (3, 3) mean acceleration vector of chest-1, chest-2, chest-3 over the window (NaN row = sensor missing)

Rules
  moving        motion > 0.3 m/s^2 (the same gate the heart-rate algorithm uses)
  steps/min     spectral peak of |a|; octave check: a peak > 150/min whose half is also strong is a harmonic -> halved,
                a peak < 70/min whose double is strong is a stride (two steps) -> doubled; median of the last 5 s
  fast walking  moving and (motion >= 1.7 m/s^2 or steps/min >= 110); walking = any other moving second
                (on the 2026-12 recordings fast walking had 96-100 steps/min but clearly stronger motion, 1.8-2.2
                vs 0.8-1.5 m/s^2 for normal walking, so intensity separates them better than step rate alone)
  sitting vs standing (at rest): trunk tilt. The "upright" orientation of every sensor is learned on the fly from
                walking seconds (people walk upright). At rest, mean angle between the current gravity vector and the
                upright one > 12 deg -> sitting (reclined trunk), else standing. Before any walking has been seen the
                angle is measured against the sensor's own Y axis (mounted vertically) with a 20 deg threshold.
  label         majority over the last 5 s (no flicker)
Limitations: a chest sensor sees the TRUNK, not the legs - sitting perfectly upright looks like standing; marching in
place is reported as walking.
"""
from __future__ import annotations

import collections

import numpy as np

G = np.arange(40.0, 201.0, 1.0)
MOVE_GATE = 0.3
FAST_STEPS = 110.0
FAST_MOTION = 1.7
TILT_SIT_REF, TILT_SIT_ABS = 12.0, 20.0
REF_TAU = 30.0                          # seconds of walking for the upright reference EMA
REF_MIN = 10                            # walking seconds needed before the reference is used


def _angle(a, b):
    c = np.clip(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12), -1.0, 1.0)
    return float(np.degrees(np.arccos(c)))


def step_rate(Ms):
    """steps/min from the motion spectrum with an octave (harmonic / stride) check."""
    i = int(np.argmax(Ms))
    f = G[i]
    if f > 150 and Ms[np.argmin(np.abs(G - f / 2))] > 0.4:
        f = f / 2
    elif f < 70 and 2 * f <= G[-1] and Ms[np.argmin(np.abs(G - 2 * f))] > 0.4:
        f = 2 * f
    return float(f)


class ActivityTracker:
    def __init__(self):
        self.ref = None                 # (3, 3) upright unit vectors per chest sensor
        self.ref_n = 0
        self.steps_hist = collections.deque(maxlen=5)
        self.label_hist = collections.deque(maxlen=5)

    def update(self, motion, Ms, gravity):
        moving = motion > MOVE_GATE
        unit = gravity / (np.linalg.norm(gravity, axis=1, keepdims=True) + 1e-12)
        ok = np.isfinite(unit).all(axis=1)
        steps = float("nan")
        if moving:
            self.steps_hist.append(step_rate(Ms))
            steps = float(np.median(self.steps_hist))
            if 70 <= steps <= 140 and ok.any():                       # walking -> learn the upright orientation
                if self.ref is None:
                    self.ref = np.where(ok[:, None], unit, np.nan)
                else:
                    upd = ok & np.isfinite(self.ref).all(axis=1)
                    new = ok & ~np.isfinite(self.ref).all(axis=1)
                    self.ref[upd] += (unit[upd] - self.ref[upd]) / REF_TAU
                    self.ref[upd] /= np.linalg.norm(self.ref[upd], axis=1, keepdims=True)
                    self.ref[new] = unit[new]
                self.ref_n += 1
        else:
            self.steps_hist.clear()
        tilt, tilt_ref = float("nan"), False
        if ok.any():
            if self.ref is not None and self.ref_n >= REF_MIN:
                use = ok & np.isfinite(self.ref).all(axis=1)
                if use.any():
                    tilt = float(np.mean([_angle(unit[s], self.ref[s]) for s in np.flatnonzero(use)]))
                    tilt_ref = True
            if not tilt_ref:
                tilt = float(np.mean([_angle(unit[s], np.array([0.0, -1.0, 0.0])) for s in np.flatnonzero(ok)]))
        if moving:
            raw = "fast walking" if (motion >= FAST_MOTION or steps >= FAST_STEPS) else "walking"
        elif np.isfinite(tilt):
            raw = "sitting" if tilt > (TILT_SIT_REF if tilt_ref else TILT_SIT_ABS) else "standing"
        else:
            raw = "rest"
        self.label_hist.append(raw)
        label = collections.Counter(self.label_hist).most_common(1)[0][0]
        return dict(activity=label, steps_per_min=steps, tilt_deg=tilt, posture_calibrated=tilt_ref)
