"""Plumbing test: does the detector state machine do what it was designed to do on made-up signals?
This checks LOGIC ONLY. It says nothing about real-world accuracy (that needs real falls)."""
import numpy as np
from fall_detect import FallConfig, run_recording, G0

FS = 500
rng = np.random.default_rng(0)
UP = np.array([0.0, -1.0, 0.0])      # rig frame: gravity reads -y when upright (as in our recordings)
LIE = np.array([0.0, 0.0, -1.0])     # lying on the back

def noise(n, s=0.01): return rng.normal(0, s, (n, 3))

def seg_still(sec, vec, s=0.01): return np.tile(vec, (int(sec * FS), 1)) + noise(int(sec * FS), s)

def seg_rot(sec, v0, v1):
    n = int(sec * FS); w = np.linspace(0, 1, n)[:, None]
    v = (1 - w) * v0 + w * v1
    return v / np.linalg.norm(v, axis=1, keepdims=True) + noise(n)

def seg_freefall(sec, level=0.2):
    n = int(sec * FS); return np.tile(UP * level, (n, 1)) + noise(n, 0.02)

def seg_impact(peak_g, vec, width_s=0.04):
    n = int(0.25 * FS); t = np.arange(n) / FS
    pulse = peak_g * np.exp(-0.5 * ((t - 0.06) / (width_s / 2.355)) ** 2)
    ring = 0.3 * peak_g * np.exp(-t / 0.05) * np.sin(2 * np.pi * 12 * t)
    return vec * (1 + pulse + ring)[:, None] + noise(n, 0.03)

def seg_walk(sec, strike_g=1.4):
    n = int(sec * FS); t = np.arange(n) / FS
    a = np.tile(UP, (n, 1)).astype(float)
    a[:, 1] += -0.25 * np.sin(2 * np.pi * 2 * t)
    a[:, 0] += 0.15 * np.sin(2 * np.pi * 1 * t)
    for k in np.arange(0.2, sec, 0.5):
        i = int(k * FS); w = int(0.04 * FS)
        a[i:i + w, 1] -= strike_g * np.hanning(w)[: len(a[i:i + w])] * 0.5
    return a + noise(n, 0.03)

def seg_struggle(sec, vec):
    n = int(sec * FS); t = np.arange(n) / FS
    return vec + np.stack([0.4 * np.sin(2 * np.pi * 1.2 * t), 0.3 * np.sin(2 * np.pi * 0.8 * t), 0 * t], 1) + noise(n, 0.02)

def build(*segs): return np.vstack(segs) * G0

scen = {
  "fall, lies still":          build(seg_still(5, UP), seg_freefall(0.25), seg_impact(5, UP), seg_rot(0.3, UP, LIE), seg_still(5, LIE)),
  "fall, then struggles":      build(seg_still(5, UP), seg_freefall(0.25), seg_impact(5, UP), seg_rot(0.3, UP, LIE), seg_struggle(5, LIE)),
  "fall, no free-fall phase":  build(seg_still(5, UP), seg_impact(4, UP), seg_rot(0.3, UP, LIE), seg_still(5, LIE)),
  "sit down hard (3 g)":       build(seg_still(5, UP), seg_impact(3, UP), seg_rot(0.3, UP, np.array([0, -1, -0.25])), seg_still(5, np.array([0, -1, -0.25]))),
  "walking":                   build(seg_walk(15)),
  "vest dropped on floor":     build(seg_still(5, UP), seg_freefall(0.25), seg_impact(6, UP), seg_rot(0.2, UP, LIE), seg_still(5, LIE)),
}
# the same fall, as a +-2 g sensor would record it
clip2 = np.clip(scen["fall, lies still"], -2 * G0, 2 * G0)

print(f"{'scenario':32s} {'sensor':8s} events")
for name, x in scen.items():
    ev, det = run_recording(x, FallConfig())
    print(f"{name:32s} {'+-16 g':8s} {[(e['level'], e['peak_g'], e['tilt_deg']) for e in ev] or '-'}")
ev, det = run_recording(clip2, FallConfig())
print(f"{'fall, lies still':32s} {'+-2 g':8s} {[(e['level'], e['peak_g'], e['tilt_deg']) for e in ev] or '-'}  (impact clipped at 2 g, threshold 2.5 g)")

# assertions = the design intent
def lv(name, cfg=FallConfig()): return max([e['level'] for e in run_recording(scen[name], cfg)[0]] or [0])
assert lv("fall, lies still") == 2
assert lv("fall, then struggles") == 1
assert lv("fall, no free-fall phase") == 2
assert lv("sit down hard (3 g)") == 0
assert lv("walking") == 0
assert lv("fall, lies still", FallConfig(require_free_fall=True)) == 2
assert lv("fall, no free-fall phase", FallConfig(require_free_fall=True)) == 0
assert max([e['level'] for e in run_recording(clip2, FallConfig())[0]] or [0]) == 0
print("\nlogic checks passed. Known open issue: 'vest dropped on floor' is indistinguishable from a fall without a worn-check.")
