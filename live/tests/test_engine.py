import os
import unittest
from pathlib import Path

import numpy as np

from heartsense_live.engine import HRv6Engine
from tests.synthetic import vest_signal

REPO = Path(__file__).resolve().parents[2]
RECORDING = REPO / "research/data/raw/newSittingStab/newSittingStab.csv"


def run(rows, chunk=50):
    eng, out = HRv6Engine(), []
    for a in range(0, len(rows), chunk):
        out += eng.push(rows[a:a + chunk])
    return out


class SyntheticEngineTest(unittest.TestCase):
    def test_resting_heart_rate(self):
        out = run(vest_signal(seconds=40, hr=72))
        self.assertGreaterEqual(len(out), 25)                             # one result per second after the warm-up
        hr = np.array([r["hr"] for r in out[-15:]])
        self.assertLess(np.abs(hr - 72).max(), 3)
        self.assertEqual(out[-1]["activity"], "standing")

    def test_output_fields(self):
        r = run(vest_signal(seconds=15))[-1]
        for k in ("t_s", "hr", "conf", "reliable", "source", "motion", "activity", "steps_per_min", "best_channel"):
            self.assertIn(k, r)

    def test_gap_restarts_and_wrap(self):
        rows = vest_signal(seconds=30)
        rows[:, 0] += 2 ** 32 - 10 * 2000 * 500                            # micros() wraps after 10 s
        rows[:, 0] %= 2 ** 32
        out = run(rows)
        self.assertGreaterEqual(len(out), 15)
        rows2 = vest_signal(seconds=30)
        rows2[7500:, 0] += 2e6                                             # 2 s hole -> restart, warm-up again
        self.assertLess(len(run(rows2)), 20)

    def test_missing_sensor_zeros(self):
        rows = vest_signal(seconds=30, hr=80)
        rows[:, 1:4] = 0.0                                                 # chest-1 missing (firmware prints 0.000)
        hr = np.array([r["hr"] for r in run(rows)[-10:]])
        self.assertLess(np.abs(hr - 80).max(), 3)

    def test_short_window_after_motion_change(self):
        rest = vest_signal(seconds=25, hr=80)
        walk = vest_signal(seconds=25, hr=80, steps_per_min=110, step_amp=3.0, seed=1)
        walk[:, 0] += rest[-1, 0] + 2000                                   # continuous time stamps
        out = run(np.vstack([rest, walk]))
        flags = [r["short_window"] for r in out]
        self.assertFalse(any(flags[:10]))                                  # steady rest: normal 10 s window
        self.assertTrue(any(flags[12:25]))                                 # start walking: 8 s window (v6.1)
        self.assertFalse(flags[-1])                                        # back to 10 s once motion is steady


@unittest.skipUnless(RECORDING.exists() or os.environ.get("HEARTSENSE_REQUIRE_DATA"),
                     "recording not extracted (python research/scripts/unpack_data.py)")
class RecordingEngineTest(unittest.TestCase):
    def test_sitting_recording_against_polar(self):
        import pandas as pd
        d = pd.read_csv(RECORDING, low_memory=False)
        acc = ["c1x", "c1y", "c1z", "c2x", "c2y", "c2z", "dx", "dy", "dz", "bx", "by", "bz"]
        rows = np.column_stack([d.t_us.to_numpy(float), d[acc].to_numpy(float)])[: 500 * 180]
        out = run(rows, chunk=500)
        t0 = d.t_us.iloc[0] / 1e6
        ref = pd.Series(pd.to_numeric(d.polar_bpm, errors="coerce").to_numpy(), index=d.t_us / 1e6 - t0).groupby(level=0).last()
        err = [abs(r["hr"] - ref.asof(r["t_s"] - 3)) for r in out if np.isfinite(ref.asof(r["t_s"] - 3))]
        self.assertLess(np.mean(err), 3.0)


if __name__ == "__main__":
    unittest.main()
