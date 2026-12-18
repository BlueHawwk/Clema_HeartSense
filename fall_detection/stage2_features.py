"""
stage2_features.py - the 7 stage-2 features of one 3 s window (300 samples x 3 axes, 100 Hz, in g).

The window is cut around the stage-1 trigger: sample 100 is the trigger, 1 s before and 2 s after.
The same 7 numbers are computed in C in stage2.h (checked by stage2_check.py).

  f0  impact peak       : max of the 20 Hz low-passed norm, samples 100..129
  f1  raw peak          : max of the unfiltered norm, samples 100..129
  f2  free-fall depth   : min of the 20 Hz low-passed norm, samples 40..99 (a fall dips towards 0 g before the hit)
  f3  posture change    : angle (deg) between the mean vector of samples 0..29 and of samples 250..299
  f4  motion after      : sum over the 3 axes of the std of samples 200..299
  f5  rest norm error   : | mean raw norm of samples 250..299 - 1 g |
  f6  motion before     : sum over the 3 axes of the std of samples 0..49
The low-pass is a 2nd-order Butterworth at 20 Hz (fs = 100 Hz), started from zero state on each window.
"""
import numpy as np
from scipy.signal import butter, sosfilt

FS = 100
WIN = 300
NAMES = ["impact_peak", "raw_peak", "freefall_depth", "posture_change_deg", "motion_after", "rest_norm_error", "motion_before"]
SOS = butter(2, 20.0, fs=FS, output="sos")


def features(X):
    """X: (N,300,3) in g -> (N,7) float64"""
    X = np.asarray(X, dtype=np.float64)
    n = np.linalg.norm(sosfilt(SOS, X, axis=1), axis=2)
    raw = np.linalg.norm(X, axis=2)
    pre = X[:, :30].mean(1)
    post = X[:, 250:].mean(1)
    cosang = (pre * post).sum(1) / (np.linalg.norm(pre, axis=1) * np.linalg.norm(post, axis=1) + 1e-9)
    tilt = np.degrees(np.arccos(np.clip(cosang, -1, 1)))
    return np.column_stack([
        n[:, 100:130].max(1),
        raw[:, 100:130].max(1),
        n[:, 40:100].min(1),
        tilt,
        X[:, 200:].std(1).sum(1),
        np.abs(raw[:, 250:].mean(1) - 1.0),
        X[:, :50].std(1).sum(1),
    ])
