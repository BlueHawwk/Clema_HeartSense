import unittest

import numpy as np

from heartsense_live.activity import G, ActivityTracker, step_rate


def spectrum(*peaks):
    s = np.zeros(len(G))
    for f, a in peaks:
        s += a * np.exp(-0.5 * ((G - f) / 2.0) ** 2)
    return s / s.max()


class StepRateTest(unittest.TestCase):
    def test_plain_peak(self):
        self.assertAlmostEqual(step_rate(spectrum((105, 1.0))), 105)

    def test_harmonic_is_halved(self):
        self.assertAlmostEqual(step_rate(spectrum((180, 1.0), (90, 0.6))), 90)

    def test_stride_is_doubled(self):
        self.assertAlmostEqual(step_rate(spectrum((50, 1.0), (100, 0.6))), 100)


class PostureTest(unittest.TestCase):
    @staticmethod
    def gravity(tilt_deg):
        th = np.radians(tilt_deg)
        return np.tile([0.0, -np.cos(th), np.sin(th)], (3, 1)) * 9.81

    def run_seconds(self, tr, n, motion, Ms, tilt):
        out = None
        for _ in range(n):
            out = tr.update(motion, Ms, self.gravity(tilt))
        return out

    def test_rest_upright_is_standing_and_reclined_is_sitting(self):
        rest = np.zeros(len(G))
        self.assertEqual(self.run_seconds(ActivityTracker(), 6, 0.05, rest, 3)["activity"], "standing")
        self.assertEqual(self.run_seconds(ActivityTracker(), 6, 0.05, rest, 30)["activity"], "sitting")

    def test_reference_learned_while_walking(self):
        tr = ActivityTracker()
        walk = self.run_seconds(tr, 15, 1.0, spectrum((100, 1.0)), 8)      # this person walks leaning 8 deg
        self.assertEqual(walk["activity"], "walking")
        self.assertAlmostEqual(walk["steps_per_min"], 100)
        self.assertTrue(self.run_seconds(tr, 1, 0.05, np.zeros(len(G)), 8)["posture_calibrated"])
        self.assertEqual(self.run_seconds(tr, 6, 0.05, np.zeros(len(G)), 10)["activity"], "standing")
        self.assertEqual(self.run_seconds(tr, 6, 0.05, np.zeros(len(G)), 28)["activity"], "sitting")

    def test_fast_walking(self):
        out = self.run_seconds(ActivityTracker(), 6, 2.0, spectrum((100, 1.0)), 5)
        self.assertEqual(out["activity"], "fast walking")


if __name__ == "__main__":
    unittest.main()
