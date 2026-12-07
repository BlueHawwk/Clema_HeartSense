"""
fall_detect.py - streaming fall detector for the 4-sensor ESP32 rig (threshold state machine).

Pipeline (one trunk sensor, 3 axes):
  500 Hz m/s^2 -> g -> block-average to 100 Hz -> two causal low-pass filters
    * 8 Hz  : gravity / posture (Ahn et al. use 8 Hz, SisFall 5 Hz)
    * 20 Hz : impact peak
  IDLE   : watch the impact norm. Impact = norm crosses impact_thr_g. A free-fall phase
           (norm < ff_thr_g for >= ff_min_s) just before it is recorded as extra evidence.
  SETTLE : wait post_wait_s, then compare posture with the reference gravity direction
           (slow average of the calm upright posture). tilt < tilt_thr_deg -> reject.
  STILL  : posture changed -> level-1 event ("possible fall"). Then require inact_s of
           inactivity -> level-2 event ("confirmed fall"). Movement -> stays level 1 only.

Every number in FallConfig is a PLACEHOLDER (literature values; tilt_thr_deg was tuned on KFall) (Ahn 2019: 0.9 g / 47.3 deg/s /
24.7 deg; KFall: 0.8 g / 25 deg; SisFall: 5 Hz low-pass). They must be re-tuned on recordings from
our chest/back placement. impact_thr_g only works on a sensor set to +-8 g or +-16 g.

Time base: sample index / sample rate (the rig streams at a fixed 500 Hz).
"""
from dataclasses import dataclass
from collections import deque
import numpy as np
from scipy.signal import butter, sosfilt, sosfilt_zi

G0 = 9.80665


@dataclass
class FallConfig:
    fs_in: float = 500.0          # input rate (Hz)
    decim: int = 5                # block-average factor -> fs = 100 Hz
    in_units_g: bool = False      # False: input is m/s^2
    lp_hz: float = 8.0            # posture low-pass
    imp_lp_hz: float = 20.0       # impact low-pass
    ff_thr_g: float = 0.6         # free fall: norm below this ...
    ff_min_s: float = 0.06        # ... for at least this long
    ff_window_s: float = 1.0      # free fall must end at most this long before the impact
    impact_thr_g: float = 2.5     # impact peak (needs +-8/16 g sensor)
    require_free_fall: bool = False
    post_wait_s: float = 1.0      # settle time after impact before measuring posture
    tilt_thr_deg: float = 50.0    # posture change needed (KFall: 40-60 deg is a plateau; 30 gave 5x more false alarms)
    inact_s: float = 2.0          # stillness window for level 2
    inact_std_g: float = 0.08     # combined per-axis std (g) of the 8 Hz vector below this = still
    calm_band_g: float = 0.15     # |norm-1| below this = calm (updates the reference gravity)
    ref_tau_s: float = 3.0        # time constant of the reference-gravity average
    refractory_s: float = 5.0
    # posture-change speed rule (off by default; see README). A fall rotates the trunk quickly,
    # lying down on a bed or dropping into a chair is slower.
    min_tilt_rate_dps: float = 0.0       # reject the candidate if the peak tilt rate is below this (0 = off)


def _angle_deg(a, b):
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < 1e-6 or nb < 1e-6:
        return 0.0
    c = float(np.clip(np.dot(a, b) / (na * nb), -1.0, 1.0))
    return float(np.degrees(np.arccos(c)))


def _tilt_features(lp_hist, g_snap, fs, post_wait_s, lead_s=0.5, step_s=0.1):
    """Features of the posture change around an impact, from the 8 Hz gravity vectors.
    lp_hist: (n,3) recent low-passed vectors, last row = end of the settle window.
    Returns peak tilt rate (deg/s), tilt at the impact instant (deg), 10%->90% rise time (s)."""
    a = np.asarray(lp_hist, dtype=float)
    n = len(a)
    i_imp = max(0, n - 1 - int(round(post_wait_s * fs)))
    ref = np.asarray(g_snap, dtype=float)
    cosv = (a @ ref) / (np.linalg.norm(a, axis=1) * np.linalg.norm(ref) + 1e-9)
    tilt = np.degrees(np.arccos(np.clip(cosv, -1.0, 1.0)))
    i0 = max(0, i_imp - int(lead_s * fs))
    k = max(1, int(step_s * fs))
    seg = tilt[i0:]
    rate = (seg[k:] - seg[:-k]) / (k / fs) if len(seg) > k else np.array([0.0])
    final = float(np.mean(tilt[-max(1, int(0.5 * fs)):]))
    rise = float("nan")
    if final > 1e-6:
        above10 = np.where(seg >= 0.1 * final)[0]
        above90 = np.where(seg >= 0.9 * final)[0]
        if len(above10) and len(above90):
            rise = max(0.0, (above90[0] - above10[0]) / fs)
    return float(np.max(rate)), float(tilt[i_imp]), rise


class FallDetector:
    def __init__(self, cfg=None):
        self.cfg = cfg or FallConfig()
        c = self.cfg
        self.fs = c.fs_in / c.decim
        self.sos_lp = butter(4, c.lp_hz, fs=self.fs, output="sos")
        self.sos_imp = butter(4, c.imp_lp_hz, fs=self.fs, output="sos")
        self.zi_lp = None
        self.zi_imp = None
        self._rem = np.zeros((0, 3))          # samples not yet forming a full block
        self.n = 0                            # decimated samples processed
        # state
        self.state = "IDLE"
        self.g_ref = None                     # reference gravity vector (g)
        self.ff_run = 0
        self.last_ff_end = -1e9
        self.prev_norm_imp = 0.0
        self.t_imp = None
        self.peak = 0.0
        self.ff_seen = False
        self.g_snap = None
        self.posture = None
        self.tilt = 0.0
        self.feat = (0.0, 0.0, float('nan'))
        self.t_level1 = None
        self.cool_until = -1.0
        self.inact_buf = []
        self.events = []
        self.n_impacts = 0                    # impact candidates (before posture/inactivity checks)
        self._recent_lp = deque(maxlen=int(2 * self.fs))
        # rolling max of the raw norm, for reporting only
        self.max_norm = 0.0

    # ------------------------------------------------------------------ public
    def process(self, xyz):
        """xyz: (n,3) array at fs_in. Returns the events produced by this chunk."""
        c = self.cfg
        x = np.asarray(xyz, dtype=float)
        if not c.in_units_g:
            x = x / G0
        x = np.vstack([self._rem, x])
        nb = len(x) // c.decim
        self._rem = x[nb * c.decim:]
        if nb == 0:
            return []
        blocks = x[:nb * c.decim].reshape(nb, c.decim, 3).mean(axis=1)
        if self.zi_lp is None:
            self.zi_lp = sosfilt_zi(self.sos_lp)[:, :, None] * blocks[0]
            self.zi_imp = sosfilt_zi(self.sos_imp)[:, :, None] * blocks[0]
        lp, self.zi_lp = sosfilt(self.sos_lp, blocks, axis=0, zi=self.zi_lp)
        imp, self.zi_imp = sosfilt(self.sos_imp, blocks, axis=0, zi=self.zi_imp)
        before = len(self.events)
        for k in range(nb):
            self._step(lp[k], imp[k], blocks[k])
        return self.events[before:]

    # ----------------------------------------------------------------- internals
    def _t(self):
        return self.n / self.fs

    def _step(self, lp, imp, raw):
        c = self.cfg
        t = self._t()
        norm_lp = float(np.linalg.norm(lp))
        norm_imp = float(np.linalg.norm(imp))
        self.max_norm = max(self.max_norm, float(np.linalg.norm(raw)))

        if self.g_ref is None:
            self.g_ref = lp.copy()

        # reference gravity: slow average, only while calm and idle
        if self.state == "IDLE" and abs(norm_lp - 1.0) < c.calm_band_g:
            a = 1.0 / (c.ref_tau_s * self.fs)
            self.g_ref = (1 - a) * self.g_ref + a * lp

        # free-fall bookkeeping
        if norm_imp < c.ff_thr_g:
            self.ff_run += 1
        else:
            if self.ff_run >= c.ff_min_s * self.fs:
                self.last_ff_end = t
            self.ff_run = 0

        if self.state == "IDLE":
            if t >= self.cool_until and norm_imp > c.impact_thr_g >= self.prev_norm_imp:
                ff_ok = (t - self.last_ff_end) <= c.ff_window_s or \
                        self.ff_run >= c.ff_min_s * self.fs
                if ff_ok or not c.require_free_fall:
                    self.state = "SETTLE"
                    self.n_impacts += 1
                    self.t_imp = t
                    self.peak = norm_imp
                    self.ff_seen = ff_ok
                    self.g_snap = self.g_ref.copy()
        elif self.state == "SETTLE":
            self.peak = max(self.peak, norm_imp)
            if t - self.t_imp >= c.post_wait_s:
                # posture = mean of the 8 Hz vector over the last 0.5 s of the settle window
                n_last = int(0.5 * self.fs)
                self.posture = np.mean(np.array(self._recent_lp)[-n_last:], axis=0) if len(self._recent_lp) >= n_last else lp
                self.tilt = _angle_deg(self.g_snap, self.posture)
                self.feat = _tilt_features(self._recent_lp, self.g_snap, self.fs, c.post_wait_s)
                if self.tilt < c.tilt_thr_deg or self.feat[0] < c.min_tilt_rate_dps:
                    self.state = "IDLE"
                    self.cool_until = t
                else:
                    self.t_level1 = t
                    self.events.append(dict(t=self.t_imp, level=1, peak_g=round(self.peak, 2),
                                            tilt_deg=round(self.tilt, 1), free_fall=self.ff_seen,
                                            tilt_rate_dps=round(self.feat[0], 1), tilt_at_impact_deg=round(self.feat[1], 1),
                                            rise_time_s=round(self.feat[2], 2)))
                    self.inact_buf = []
                    self.state = "STILL"
        elif self.state == "STILL":
            self.inact_buf.append(lp.copy())
            if t - self.t_level1 >= c.inact_s:
                # total per-axis spread of the 8 Hz vector: catches movement that keeps the norm near 1 g
                still = float(np.sqrt(np.sum(np.var(np.array(self.inact_buf), axis=0)))) < c.inact_std_g
                if still:
                    self.events.append(dict(t=self.t_imp, level=2, peak_g=round(self.peak, 2),
                                            tilt_deg=round(self.tilt, 1), free_fall=self.ff_seen,
                                            tilt_rate_dps=round(self.feat[0], 1), tilt_at_impact_deg=round(self.feat[1], 1),
                                            rise_time_s=round(self.feat[2], 2)))
                self.state = "IDLE"
                self.cool_until = t + c.refractory_s
                self.g_ref = lp.copy() if still else self.g_ref

        self._recent_lp.append(lp.copy())
        self.prev_norm_imp = norm_imp
        self.n += 1


def run_recording(xyz, cfg=None, chunk=5000):
    """Convenience: feed a whole (N,3) array in chunks, return (events, detector)."""
    det = FallDetector(cfg)
    for i in range(0, len(xyz), chunk):
        det.process(xyz[i:i + chunk])
    return det.events, det
