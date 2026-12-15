"""
sim_fall_mujoco.py - synthetic falls for the 4-sensor rig, from a MuJoCo rigid-body humanoid.

What it does
  * builds a simple humanoid (pelvis, torso, head, arms, legs) with joint springs, about 78 kg / 1.75 m
  * puts four virtual accelerometers on it: c1, c2, d on the chest front, b on the back
  * stands it up for a few seconds, pushes it until it tips over, lets it lie
  * writes each run in the same CSV layout as our own recordings
        t_us,sec,c1x,c1y,c1z,c2x,c2y,c2z,dx,dy,dz,bx,by,bz,label,polar_bpm      (500 Hz, m/s^2)
    so fall_detect.py / eval_adl.py work on it unchanged.

Sensor frame (same as the rig: upright gravity reads about -9.8 on Y)
    chest sensors: X = body right, Y = down, Z = anterior (out of the chest)
    back sensor  : X = body left,  Y = down, Z = posterior (out of the back)
The real X/Z orientation of the sensors on the vest is not known here, only Y is matched.

Sensor model: per-sensor range (c1, c2, d +-2 g, b +-16 g like 4_sensors_fall.ino), the LSB of
that range, white noise. No sensor bandwidth model.

IMPORTANT - NOT CALIBRATED. Impact peaks depend on the contact softness (floor_solref, body
solref) and on how stiff the body is. Until these are tuned against real dummy drops, use the
peaks only to compare conditions (direction, placement), not as absolute thresholds.

Usage
    python sim_fall_mujoco.py --n 60 --out sim_out --seed 0 --detect
"""
import argparse
import os
import sys

import numpy as np

try:
    import mujoco
except ImportError:  # pragma: no cover
    sys.exit("pip install mujoco")

G0 = 9.80665
FS = 500.0
DT = 1.0 / FS
SENSORS = ["c1", "c2", "d", "b"]
# per-sensor full scale (g) and LSB (m/s^2 per count), like 4_sensors_fall.ino
RANGE_G = {"c1": 2, "c2": 2, "d": 2, "b": 16}
LSB = {"c1": 0.598e-3, "c2": 0.598e-3, "d": 0.598e-3, "b": 4.788e-3}


def build_xml(scale=1.0, mass_scale=1.0, knee_k=2000.0, hip_k=600.0, waist_k=400.0,
              floor_solref=0.02, body_solref=0.02, friction=0.8, soft_solref=None):
    s = scale
    m = mass_scale
    bs = f"{body_solref} 1"
    ts = f"{soft_solref if soft_solref is not None else body_solref} 1"   # soft tissue: pelvis, trunk, head, arms, thighs
    return f"""
<mujoco model="fall_dummy">
  <option timestep="{DT}" gravity="0 0 -9.81" integrator="implicitfast"/>
  <visual>
    <headlight ambient="0.55 0.55 0.55" diffuse="0.7 0.7 0.7" specular="0.1 0.1 0.1"/>
    <global offwidth="1280" offheight="720"/>
  </visual>
  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.93 0.95 0.98" rgb2="0.78 0.82 0.9" width="64" height="64"/>
    <texture name="grid" type="2d" builtin="checker" rgb1="0.82 0.84 0.88" rgb2="0.68 0.72 0.78" width="128" height="128"/>
    <material name="grid" texture="grid" texrepeat="12 12" reflectance="0"/>
  </asset>
  <default>
    <geom solref="{bs}" friction="{friction} 0.02 0.01" condim="3" rgba="0.55 0.58 0.64 1"/>
    <joint armature="0.01"/>
  </default>
  <worldbody>
    <geom name="floor" type="plane" size="6 6 0.1" material="grid" rgba="1 1 1 1" solref="{floor_solref} 1" friction="{friction} 0.02 0.01"/>
    <body name="pelvis" pos="0 0 {0.95*s}">
      <freejoint name="root"/>
      <geom type="box" size="{0.08*s} {0.15*s} {0.08*s}" mass="{10*m}" solref="{ts}"/>
      <body name="torso" pos="0 0 {0.12*s}">
        <joint name="waist" type="ball" stiffness="{waist_k}" damping="25"/>
        <geom type="box" pos="0 0 {0.26*s}" size="{0.09*s} {0.16*s} {0.26*s}" mass="{30*m}" solref="{ts}"/>
        <!-- vest (visual only: no contacts, negligible mass) -->
        <geom name="vest_front" type="box" pos="{0.105*s} 0 {0.27*s}" size="{0.014*s} {0.168*s} {0.25*s}" contype="0" conaffinity="0" mass="0.001" rgba="0.95 0.5 0.1 1"/>
        <geom name="vest_back" type="box" pos="{-0.105*s} 0 {0.27*s}" size="{0.014*s} {0.168*s} {0.25*s}" contype="0" conaffinity="0" mass="0.001" rgba="0.95 0.5 0.1 1"/>
        <geom name="vest_strapL" type="box" pos="0 {0.11*s} {0.525*s}" size="{0.105*s} {0.035*s} {0.01*s}" contype="0" conaffinity="0" mass="0.001" rgba="0.95 0.5 0.1 1"/>
        <geom name="vest_strapR" type="box" pos="0 {-0.11*s} {0.525*s}" size="{0.105*s} {0.035*s} {0.01*s}" contype="0" conaffinity="0" mass="0.001" rgba="0.95 0.5 0.1 1"/>
        <site name="c1" pos="{0.122*s} -0.06 {0.38*s}" xyaxes="0 -1 0  0 0 -1" size="0.04" rgba="1 0.15 0.15 1"/>
        <site name="c2" pos="{0.122*s} 0.06 {0.38*s}" xyaxes="0 -1 0  0 0 -1" size="0.04" rgba="1 0.15 0.15 1"/>
        <site name="d"  pos="{0.122*s} 0 {0.25*s}" xyaxes="0 -1 0  0 0 -1" size="0.04" rgba="1 0.6 0 1"/>
        <site name="b"  pos="{-0.122*s} 0 {0.30*s}" xyaxes="0 1 0  0 0 -1" size="0.045" rgba="0.1 0.8 1 1"/>
        <body name="head" pos="0 0 {0.58*s}">
          <joint name="neck" type="ball" stiffness="30" damping="3"/>
          <geom type="sphere" size="{0.10*s}" mass="{5*m}" solref="{ts}"/>
        </body>
        <body name="armL" pos="0 {0.21*s} {0.48*s}">
          <joint name="shoL" type="ball" stiffness="3" damping="1.5"/>
          <geom type="capsule" fromto="0 0 0 0 0 {-0.28*s}" size="{0.045*s}" mass="{2*m}" solref="{ts}"/>
          <body name="foreL" pos="0 0 {-0.28*s}">
            <joint name="elbL" type="hinge" axis="0 -1 0" range="0 2.5" stiffness="2" damping="1"/>
            <geom type="capsule" fromto="0 0 0 0 0 {-0.26*s}" size="{0.04*s}" mass="{2*m}" solref="{ts}"/>
          </body>
        </body>
        <body name="armR" pos="0 {-0.21*s} {0.48*s}">
          <joint name="shoR" type="ball" stiffness="3" damping="1.5"/>
          <geom type="capsule" fromto="0 0 0 0 0 {-0.28*s}" size="{0.045*s}" mass="{2*m}" solref="{ts}"/>
          <body name="foreR" pos="0 0 {-0.28*s}">
            <joint name="elbR" type="hinge" axis="0 -1 0" range="0 2.5" stiffness="2" damping="1"/>
            <geom type="capsule" fromto="0 0 0 0 0 {-0.26*s}" size="{0.04*s}" mass="{2*m}" solref="{ts}"/>
          </body>
        </body>
      </body>
      <body name="thighL" pos="0 {0.09*s} {-0.06*s}">
        <joint name="hipL" type="ball" stiffness="{hip_k}" damping="30"/>
        <geom type="capsule" fromto="0 0 0 0 0 {-0.42*s}" size="{0.07*s}" mass="{8*m}" solref="{ts}"/>
        <body name="shinL" pos="0 0 {-0.42*s}">
          <joint name="kneeL" type="hinge" axis="0 1 0" range="0 2.4" stiffness="{knee_k}" damping="30"/>
          <geom type="capsule" fromto="0 0 0 0 0 {-0.40*s}" size="{0.05*s}" mass="{3.5*m}"/>
          <geom type="box" pos="{0.05*s} 0 {-0.44*s}" size="{0.13*s} {0.05*s} {0.04*s}" mass="{1.2*m}"/>
        </body>
      </body>
      <body name="thighR" pos="0 {-0.09*s} {-0.06*s}">
        <joint name="hipR" type="ball" stiffness="{hip_k}" damping="30"/>
        <geom type="capsule" fromto="0 0 0 0 0 {-0.42*s}" size="{0.07*s}" mass="{8*m}" solref="{ts}"/>
        <body name="shinR" pos="0 0 {-0.42*s}">
          <joint name="kneeR" type="hinge" axis="0 1 0" range="0 2.4" stiffness="{knee_k}" damping="30"/>
          <geom type="capsule" fromto="0 0 0 0 0 {-0.40*s}" size="{0.05*s}" mass="{3.5*m}"/>
          <geom type="box" pos="{0.05*s} 0 {-0.44*s}" size="{0.13*s} {0.05*s} {0.04*s}" mass="{1.2*m}"/>
        </body>
      </body>
    </body>
  </worldbody>
  <sensor>
    <accelerometer name="c1" site="c1"/>
    <accelerometer name="c2" site="c2"/>
    <accelerometer name="d" site="d"/>
    <accelerometer name="b" site="b"/>
  </sensor>
</mujoco>
"""


def _tilt_deg(data, body_id):
    zaxis = data.xmat[body_id].reshape(3, 3)[:, 2]
    return float(np.degrees(np.arccos(np.clip(zaxis[2], -1, 1))))


def simulate(rng, stand_s=4.0, lie_s=5.0, max_fall_s=3.0, noise=0.03, params=None, on_step=None):
    """One fall. Returns (array (N, 12) m/s^2 clipped/quantised, meta dict)."""
    p = dict(
        heading=rng.uniform(0, 2 * np.pi),          # 0 = forward, pi = backward, +-pi/2 = sideways
        force=rng.uniform(200, 380),                # push (N), released at 10 deg tilt
        knee_k=float(rng.choice([2000.0, 800.0])),   # standing stiffness
        buckle=bool(rng.random() < 0.4),              # knees give way when the push starts (syncope-like)
        knee_k_low=float(rng.choice([30.0, 100.0])),
        hip_k=float(rng.choice([600.0, 400.0])),
        waist_k=float(rng.choice([400.0, 300.0])),
        scale=rng.uniform(0.92, 1.06),
        mass_scale=rng.uniform(0.85, 1.25),
        floor_solref=float(rng.choice([0.01, 0.02, 0.04])),   # smaller = harder floor
        body_solref=float(rng.choice([0.01, 0.02, 0.03])),
        soft_solref=float(rng.choice([0.02, 0.03])),  # contact softness of pelvis/trunk/head/arms/thighs; bigger = body sinks into the floor (see README)
        friction=rng.uniform(0.5, 1.0),
    )
    if params:
        p.update(params)
    model = mujoco.MjModel.from_xml_string(build_xml(
        p["scale"], p["mass_scale"], p["knee_k"], p["hip_k"], p["waist_k"],
        p["floor_solref"], p["body_solref"], p["friction"], p["soft_solref"]))
    data = mujoco.MjData(model)
    # hold the standing pose: spring reference = initial pose (qpos0 is the upright pose)
    mujoco.mj_forward(model, data)
    torso = model.body("torso").id
    pelvis = model.body("pelvis").id

    for _ in range(int(0.8 * FS)):      # pre-roll: let the model settle on the floor, not recorded
        mujoco.mj_step(model, data)
    data.qvel[:] = 0
    mujoco.mj_forward(model, data)
    n_stand = int(stand_s * FS)
    n_total = int((stand_s + max_fall_s + lie_s) * FS)
    out = np.zeros((n_total, 12))
    sid = [int(model.sensor(n).adr[0]) for n in SENSORS]
    pushing = False
    t_push = None
    stand_tilt = 0.0
    sink = 0.0
    knee_j = [model.joint("kneeL").id, model.joint("kneeR").id]
    t_end = n_total
    hx, hy = np.cos(p["heading"]), np.sin(p["heading"])
    ramp_s = 0.25
    for i in range(n_total):
        data.xfrc_applied[:] = 0
        tilt = _tilt_deg(data, pelvis)
        if i < n_stand:
            stand_tilt = max(stand_tilt, tilt)
        if i >= n_stand and not pushing and t_push is None:
            pushing = True
            t_push = i
            if p["buckle"]:
                for j in knee_j:
                    model.jnt_stiffness[j] = p["knee_k_low"]
        if pushing:
            k = min(1.0, (i - t_push) * DT / ramp_s)
            f = p["force"] * k
            data.xfrc_applied[torso, 0] = f * hx
            data.xfrc_applied[torso, 1] = f * hy
            if tilt > 10.0 or (i - t_push) * DT > 1.5:
                pushing = False
        mujoco.mj_step(model, data)
        if t_push is not None and data.ncon:
            sink = min(sink, min(c.dist for c in data.contact[:data.ncon]))
        if on_step is not None:
            on_step(model, data, i)
        for j, a in enumerate(sid):
            out[i, 3 * j:3 * j + 3] = data.sensordata[a:a + 3]
    end_tilt = _tilt_deg(data, torso)

    # sensor model: range, quantisation, noise
    for j, sname in enumerate(SENSORS):
        sl = slice(3 * j, 3 * j + 3)
        x = out[:, sl] + rng.normal(0, noise, out[:, sl].shape)
        lim = RANGE_G[sname] * G0
        x = np.clip(x, -lim, lim)
        out[:, sl] = np.round(x / LSB[sname]) * LSB[sname]

    # impact time: first time after push where back-sensor norm exceeds 2.5 g
    nb = np.linalg.norm(out[:, 9:12], axis=1) / G0
    after = np.arange(n_total) > (t_push or 0)
    hit = np.where((nb > 2.5) & after)[0]
    t_imp = (hit[0] / FS) if len(hit) else None
    meta = dict(p)
    meta.update(
        t_push_s=(t_push or 0) / FS, t_impact_s=t_imp, end_tilt_deg=round(end_tilt, 1),
        stand_tilt_deg=round(stand_tilt, 1), max_sink_cm=round(-sink * 100, 1),
        peak_g_c1=round(float(np.linalg.norm(out[after, 0:3], axis=1).max() / G0), 2),
        peak_g_c2=round(float(np.linalg.norm(out[after, 3:6], axis=1).max() / G0), 2),
        peak_g_d=round(float(np.linalg.norm(out[after, 6:9], axis=1).max() / G0), 2),
        peak_g_b=round(float(nb[after].max()), 2),
    )
    return out, meta


def write_csv(path, arr, t_push_s):
    n = len(arr)
    t = np.arange(n)
    label = np.where(t / FS >= t_push_s, "fall_sim", "none")
    with open(path, "w") as f:
        f.write("t_us,sec,c1x,c1y,c1z,c2x,c2y,c2z,dx,dy,dz,bx,by,bz,label,polar_bpm\n")
        for i in range(n):
            f.write(f"{1691650000 + int(i * 2000)},{i / FS:.3f},"
                    + ",".join(f"{v:.3f}" for v in arr[i]) + f",{label[i]},0\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--out", default="sim_out")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--detect", action="store_true", help="run fall_detect.py on the back sensor")
    ap.add_argument("--no-csv", action="store_true", help="only the summary, no per-run CSV files")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    rows = []
    det_ok = [0, 0]  # level1, level2 detected
    valid = 0
    if a.detect:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from fall_detect import FallConfig, run_recording
    for k in range(a.n):
        arr, meta = simulate(rng)
        name = f"sim_{k:03d}"
        # a run counts only if the dummy actually ended up lying down
        meta["fell"] = bool(meta["end_tilt_deg"] > 55 and meta["stand_tilt_deg"] < 3.0
                            and meta["t_impact_s"] is not None)
        if not a.no_csv:
            write_csv(os.path.join(a.out, name + ".csv"), arr, meta["t_push_s"])
        if a.detect:
            ev, _ = run_recording(arr[:, 9:12], FallConfig())
            l1 = [e for e in ev if e["level"] >= 1]
            l2 = [e for e in ev if e["level"] >= 2]
            meta["det_l1"] = len(l1) > 0
            meta["det_l2"] = len(l2) > 0
            if meta["fell"]:
                valid += 1
                det_ok[0] += meta["det_l1"]
                det_ok[1] += meta["det_l2"]
        meta["name"] = name
        rows.append(meta)
    import csv
    keys = sorted({k for r in rows for k in r})
    with open(os.path.join(a.out, "sim_meta.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    fell = sum(r["fell"] for r in rows)
    print(f"{a.n} runs, {fell} ended lying down (tilt > 55 deg)")
    if a.detect and valid:
        print(f"detector on back sensor, runs that fell: level 1 {det_ok[0]}/{valid}, level 2 {det_ok[1]}/{valid}")


if __name__ == "__main__":
    main()
