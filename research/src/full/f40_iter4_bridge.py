"""Bridge: every iteration-4/5 benchmark method (src/bench/algos.py A00-A29, src/bench/algos2.py B01-B08, v5) run
unchanged through the full harness, so that it is compared with v6 on ALL recordings R01-R17 (iteration 4 used only
R01-R10). The implementations are imported, not copied; their evidence goes to the same tail as v6 (B01 is a native
tracker). Not included: A18-A21 (neural networks, excluded by decision) and B06 (median vote of other trackers, an
ensemble of methods already listed).
"""
from __future__ import annotations

import numpy as np

from src.bench import algos as A, algos2 as B, core as C, v5
from src.full.common import Result

SOURCE = "this project, iterations 4-5 (catalogue sections J, L)"


def _dsp(name):
    def f(ctx):
        c = ctx.c
        F, has = A.DSP[name](c, {"mot": C.motion_feats(c)})
        return Result(native=None, evidence=np.nan_to_num(F), has=np.asarray(has, bool))
    return f


def _b(fn, **kw):
    def f(ctx):
        F, has, _ = fn(ctx.c, **kw)
        return Result(native=None, evidence=np.nan_to_num(F), has=np.asarray(has, bool))
    return f


def b01(ctx):
    fr = B.run_troika(ctx.c)
    return Result(native=fr.hr.to_numpy(), evidence=None, has=np.isfinite(fr.hr.to_numpy()))


def v5_(ctx):
    F, has, _ = v5.evidence(ctx.c)
    return Result(native=None, evidence=F, has=has)


VARIANTS = {f"I4_{n}": _dsp(n) for n in A.DSP}
VARIANTS.update({
    "I4_B01_troika_tracker": b01,
    "I4_B02_wfpv_wiener": _b(B.wiener),
    "I4_B03_sqi_switching": _b(B.sqi_switch),
    "I4_B04_clie_bayes": _b(B.clie),
    "I4_B05_specmar_subtraction": _b(B.specsub),
    "I4_B03a_k2": _b(B.sqi_switch_k, k=2, pool="z+mf"),
    "I4_B03b_k3": _b(B.sqi_switch_k, k=3, pool="z+mf"),
    "I4_B03c_k2_weighted": _b(B.sqi_switch_k, k=2, pool="z+mf", weight=True),
    "I4_B03d_k1_z_only": _b(B.sqi_switch_k, k=1, pool="z"),
    "I4_B03e_k1_with_fb": _b(B.sqi_switch_k, k=1, pool="z+mf+fb"),
    "I4_B03g_k1_incl_back": _b(B.sqi_switch_k, k=1, pool="z4+mf"),
    "I4_B07_v6_prominence": _b(B.v6_q, quality="prominence"),
    "I4_B08_v6_agreement": _b(B.v6_q, quality="agree"),
    "I4_v5": v5_,
})
