"""Synthetic vest signals for the tests: heartbeats (short 30 Hz bursts on the chest z axes), gravity, optional steps."""
from __future__ import annotations

import numpy as np

FS = 500


def vest_signal(seconds=40.0, hr=72.0, steps_per_min=0.0, step_amp=0.0, tilt_deg=0.0, noise=0.02, seed=0):
    """Rows in firmware format [t_us, c1x..bz] (m/s^2).

    Sensors hang vertically: gravity along -Y. `tilt_deg` leans the trunk back (rotation about X).
    """
    rng = np.random.default_rng(seed)
    n = int(seconds * FS)
    t = np.arange(n) / FS
    beats = np.zeros(n)
    k = np.arange(int(0.06 * FS))
    burst = np.sin(2 * np.pi * 30 * k / FS) * np.hanning(len(k))
    for tb in np.arange(0.3, seconds, 60.0 / hr):
        i = int(tb * FS)
        beats[i:i + len(k)] += burst[: max(0, min(len(k), n - i))]
    th = np.radians(tilt_deg)
    g = 9.81 * np.array([0.0, -np.cos(th), np.sin(th)])
    step = step_amp * np.sin(2 * np.pi * (steps_per_min / 60.0) * t) if steps_per_min else np.zeros(n)
    rows = np.zeros((n, 13))
    rows[:, 0] = np.arange(n) * 2000.0
    for s in range(4):
        acc = np.tile(g, (n, 1)) + noise * rng.standard_normal((n, 3))
        acc[:, 1] += step                                   # vertical bounce of walking
        if s < 3:                                           # chest sensors feel the heart, the back one barely
            acc[:, 2] += 0.15 * beats
        rows[:, 1 + 3 * s: 4 + 3 * s] = acc
    return rows
