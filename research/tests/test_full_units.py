"""Unit checks of the building blocks of src/full on synthetic signals with known answers.
Run: python -m unittest tests.test_full_units -v   (from research/)"""
import unittest

import numpy as np

from src.full import f03_nls, f04_hmusic, f07_wfpv, f12_vmd_emd, f16_yin, f17_swipe, f22_dtw_sqi, sparse
from src.full.common import ENV_FS, G

rng = np.random.default_rng(1)
t = np.arange(500) / ENV_FS


def pulse(bpm, n=500, noise=0.3):
    """Envelope-like periodic pulse train with harmonics + noise, z-scored."""
    ph = (np.arange(n) / ENV_FS * bpm / 60) % 1
    x = np.exp(-0.5 * ((ph - 0.2) / 0.05) ** 2) + 0.5 * np.exp(-0.5 * ((ph - 0.45) / 0.05) ** 2)
    x = x + noise * rng.standard_normal(n)
    return (x - x.mean()) / x.std()


class T(unittest.TestCase):
    def test_mfocuss_recovers_sinusoid(self):
        M, N = 200, 1024
        x = np.cos(2 * np.pi * 50 / N * np.arange(M)) + 0.5 * np.cos(2 * np.pi * 120 / N * np.arange(M))
        X = sparse.m_focuss(sparse.fourier_dictionary(M, N), x.astype(complex), p=0.8, lam=1e-3, iters=10)[:, 0]
        top = set(np.argsort(np.abs(X[: N // 2]))[-2:])
        self.assertEqual(top, {50, 120})

    def test_nls_and_music_f0(self):
        for bpm in (65, 110, 150):
            x = pulse(bpm)
            J = f03_nls.costs(np.stack([x, pulse(bpm)]), np.array([True, True]))
            Jb = J.min(0)
            self.assertLessEqual(abs(G[np.argmin(Jb)] - bpm), 2)
            R = f04_hmusic.cov(x)
            Jm = f04_hmusic.costs(R)
            self.assertLessEqual(abs(G[np.unravel_index(np.argmin(Jm), Jm.shape)[1]] - bpm), 3)

    def test_yin_and_swipe(self):
        for bpm in (60, 95, 140):
            x = pulse(bpm, noise=0.02)   # YIN's absolute threshold (0.1) needs a clean signal; with more noise it
            dp = f16_yin.cmnd(x, 0, 500 - f16_yin.TMAX - 2 - f16_yin.TMAX // 2)
            tau, _ = f16_yin.pick(dp)
            self.assertLessEqual(abs(60 * ENV_FS / tau - bpm), 3)
            # falls back to the global minimum, which is often a period multiple (seen on real data)
            self.assertLessEqual(abs(G[np.argmax(f17_swipe.scores(pulse(bpm, noise=0.3)))] - bpm), 3)

    def test_vmd_emd(self):
        x = np.sin(2 * np.pi * 1.5 * t) + 0.5 * np.sin(2 * np.pi * 4 * t)
        m, c = f12_vmd_emd.vmd(x, K=2)
        self.assertTrue(np.allclose(np.sort(c), [90, 240], atol=8))
        imfs = f12_vmd_emd.emd(x)
        self.assertLess(np.std(imfs.sum(0) - x), 0.2)          # IMFs + residual ~ signal; first IMF = 4 Hz
        zc = len(np.flatnonzero(np.diff(np.sign(imfs[0])))) / 2 / 10
        self.assertAlmostEqual(zc, 4.0, delta=0.3)

    def test_wfpv_moving_matches_matlab(self):
        x = np.arange(1.0, 9.0)
        self.assertTrue(np.allclose(f07_wfpv.moving(x, 3), [2, 2, 3, 4, 5, 6, 7, 7]))
        self.assertTrue(np.allclose(f07_wfpv.moving(x, 4)[:2], [2.5, 2.5]))

    def test_viterbi_toy(self):
        logE = np.log(np.array([[0.9, 0.1, 0.9], [0.1, 0.9, 0.1]]))
        stay = np.log(np.array([[0.99, 0.01], [0.01, 0.99]]))
        self.assertEqual(list(f07_wfpv.viterbi(-logE * 0 + logE, stay)), [0, 0, 0])

    def test_dtw(self):
        a = np.sin(np.linspace(0, 6, 40))
        self.assertAlmostEqual(f22_dtw_sqi.dtw(a, a, 4), 0.0)
        self.assertLess(f22_dtw_sqi.dtw(a, np.roll(a, 2), 4), f22_dtw_sqi.dtw(a, -a, 4))


if __name__ == "__main__":
    unittest.main()
