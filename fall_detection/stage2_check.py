"""
stage2_check.py - does the C code (stage2.h, float32) give the same features, logit and decision as Python?

Compiles stage2_check.c with gcc, runs it on every window of the npz and compares with stage2_features.py and the model in
stage2_model.json. Usage: python3 stage2_check.py windows_1p9.npz
"""
import json
import subprocess
import sys
import tempfile
import os

import numpy as np

import stage2_features as SF

d = np.load(sys.argv[1])
X, y = d["X"], d["y"]
keep = y >= 0
X = np.ascontiguousarray(X[keep], dtype=np.float32)
m = json.load(open("stage2_model.json"))

tmp = tempfile.mkdtemp()
exe = os.path.join(tmp, "stage2_check")
subprocess.run(["gcc", "-O2", "-o", exe, "stage2_check.c", "-lm"], check=True)
binf = os.path.join(tmp, "w.bin")
with open(binf, "wb") as f:
    f.write(np.int32(len(X)).tobytes())
    f.write(X.tobytes())
res = subprocess.run([exe, binf], capture_output=True, text=True, check=True).stdout.split("\n")
C = np.array([[float(v) for v in line.split()] for line in res if line.strip()])
assert C.shape == (len(X), 8), C.shape

Fp = SF.features(X.astype(np.float64))
logit_p = ((Fp - np.array(m["mean"])) / np.array(m["scale"])) @ np.array(m["coef"]) + m["intercept"]
thr = m["threshold_logit"]

lines = [f"windows checked: {len(X)}"]
for k, nme in enumerate(SF.NAMES):
    diff = np.abs(C[:, k] - Fp[:, k])
    lines.append(f"  feature {nme:20s} max abs diff {diff.max():.2e}   max rel diff {np.max(diff / (np.abs(Fp[:, k]) + 1e-6)):.2e}")
dl = np.abs(C[:, 7] - logit_p)
lines.append(f"  logit max abs diff {dl.max():.2e}")
dec_c, dec_p = C[:, 7] > thr, logit_p > thr
dis = np.sum(dec_c != dec_p)
lines.append(f"  decisions that differ (threshold {thr:.3f}): {dis} of {len(X)}")
if dis:
    lines.append(f"  closest differing window is {np.min(np.abs(logit_p[dec_c != dec_p] - thr)):.1e} from the threshold")
lines.append(f"  falls accepted: python {dec_p[y[keep] == 1].mean():.3f}   C {dec_c[y[keep] == 1].mean():.3f}")
print("\n".join(lines))
os.makedirs("results", exist_ok=True)
open("results/stage2_parity.txt", "w").write("\n".join(lines) + "\n")
