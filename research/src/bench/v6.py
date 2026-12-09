"""SCT v6 candidates: SQI switching (CinC-2014-style single best channel per window) combined with v5.
  H2: rest (motion <= 0.3) -> v5 evidence (A27 at rest); moving -> SQI switching over z(c1,c2,dev) RMS + matched filter
  H3: rest -> SQI switching over z + matched filter + 24 filterbank channels; moving -> SQI switching over z + mf
Motion reference c1,c2,dev; same v4 tail."""
from __future__ import annotations

import numpy as np

from src.bench import core as C, algos2 as B, v5


def evidence(c, variant="H2"):
    Fm, hm, motv = B.sqi_switch_k(c, k=1, pool="z+mf")
    if variant == "H2":
        Fr, hr_, _ = v5.evidence(c)
    else:
        Fr, hr_, _ = B.sqi_switch_k(c, k=1, pool="z+mf+fb")
    mv = (motv[0] > 0.3)[:, None]
    return np.where(mv, Fm, Fr), hm | hr_, motv


def estimate(c, variant="H2"):
    F, has, motv = evidence(c, variant)
    hr, conf, D = C.tail(F, has, *motv)
    return C.frame(c, np.where(has, hr, np.nan), conf, D)
