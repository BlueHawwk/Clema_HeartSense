"""SCT v5 candidate (K7): motion-gated hybrid of the two finalist families.
  motion <= 0.7 m/s^2 : A27 evidence (autogram filterbank + periodic component analysis), sensors c1,c2,dev (no back)
  motion  > 0.7       : v4 evidence from chest-1 only (z RMS 20-60/30-80 ACF + 0.3 matched filter)
                         -> falls back to the A27 evidence when chest-1 is missing in the window
Motion reference (level + cadence): chest-1, chest-2, device (back excluded, E22). Same v4 tail."""
from __future__ import annotations

import numpy as np

from src.bench import core as C, algos as A

GATE = 0.7
MOT = (0, 1, 2)


def _restrict(c, sens):
    cc = dict(c)
    cc["rms_b20"], cc["rms_b30"] = c["rms_b20"][:, list(sens)], c["rms_b30"][:, list(sens)]
    cc["fb"] = c["fb"][:, [b * 3 + s for b in range(8) for s in sens if s < 3]]
    return cc


def evidence(c):
    cm = dict(c); cm["low"] = c["low"][:, list(MOT)]
    mot = C.motion_feats(cm)
    ctx = {"mot": mot}
    cc = _restrict(c, (0, 1, 2))
    Fa, ha = A.fb_autogram(cc, ctx)
    Fp, _ = A.pica(cc, ctx)
    F5 = 0.5 * (Fa + Fp)
    F1 = C.channel_maps(c, ["mf"])[0]
    F0c1, h3, _ = C.channel_maps(_restrict(c, (0,)), ["rms_b20", "rms_b30"])
    F3 = 0.7 * F0c1 + 0.3 * F1
    use3 = (mot[0] > GATE) & h3
    return np.where(use3[:, None], F3, F5), ha | h3, mot


def estimate(c):
    F, has, mot = evidence(c)
    hr, conf, D = C.tail(F, has, *mot)
    return C.frame(c, np.where(has, hr, np.nan), conf, D)
