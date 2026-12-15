# Fall detection (first draft)

Files
- `fall_detect.py`      streaming threshold detector (impact -> posture change -> inactivity), all thresholds are literature placeholders
- `test_synthetic.py`   logic test on made-up signals (not an accuracy test): `python3 test_synthetic.py`
- `eval_adl.py`         false-alarm check on our walking/marching recordings: `python3 eval_adl.py <folder with csv files>`
- `adl_false_alarm_report.csv`  output of the above
- `4_sensors_fall.ino`  copy of 4_sensors.ino with the accelerometer range set per sensor (back = +-16 g, others +-2 g). Not compiled or flashed yet.

Not done / open
- Never run on a real fall. Thresholds (0.6 g free fall, 2.5 g impact, 50 deg posture, 2 s inactivity) are untuned for chest/back placement.
- No public dataset evaluated yet (KFall was removed: access is by request and it may not be passed on to third parties; commercial use unclear). Candidates: SisFall (CC BY), FallAllD (CC BY 4.0, IEEE login).
- A vest dropped on the floor is detected as a fall (needs a "worn" check, e.g. SCG present or chest/back sensors agreeing).
- Our recordings are +-2 g: impacts above 2 g per axis are clipped, so real marching/walking peaks are unknown.

Earlier threshold numbers that came from KFall were removed. The thresholds are untuned placeholders until they are checked on a licensed dataset and on our own recordings.


## Simulated falls (MuJoCo) - `sim_fall_mujoco.py`, `render_fall.py`

`pip install mujoco`, then `python sim_fall_mujoco.py --n 60 --out sim_out --seed 0 --detect`.
A 78 kg rigid humanoid is pushed over (forward, backward, sideways; stiff or buckling knees;
random mass, height, friction). The vest (orange panels on chest and back) is only drawn: no contacts and
negligible mass, so real vest weight/stiffness is not modelled. Four virtual accelerometers (c1, c2, d on the chest, b on the back)
are written in our own CSV layout (500 Hz, m/s^2, +-2 g chest / +-16 g back).
`python view_fall.py` opens a live 3D window (mouse: rotate/zoom; macOS: `mjpython view_fall.py`).
`python render_fall.py --heading 0 --out fall.mp4` makes a slow-motion video with the sensor traces
next to it (needs ffmpeg; on Linux without a display set MUJOCO_GL=egl).

Status: **not calibrated, and the peaks are probably too high for a vest on a person.**
- Contact in MuJoCo is soft: the body always sinks a little into the floor (here 2-8 cm, logged as
  `max_sink_cm` in sim_meta.csv). Making the contact softer (`soft_solref`) lowers the peak only by
  letting the body sink deeper into the floor (0.4 gives 40 cm), which looks wrong and is not a
  model of tissue, so the random draw is limited to 0.02-0.03.
- Back-sensor peak (20 Hz filtered, what the detector sees): about 13-14 g for these settings. Real people falling onto a safety mat give lower peaks (a mat is a thick
  soft layer); it is not modelled here, and no measured reference is in this repo yet.
- Detector on 60 sims: level 1 60/60, level 2 59/60. This only shows the logic and the file chain work,
  it is not a sensitivity estimate.

Next step: record 5-10 real dummy drops on the mat we will use. If the real peaks are far below the
sim, model the mat as its own soft box (feet on the stiff floor, body on the mat) and tune its
softness to the real peaks; then use the sim for direction and placement comparisons. It does not
produce walking or marching, so false alarms still need real data. Sensor X/Z orientation on the
vest is a guess, only Y matches the rig.


## Stage 1 + stage 2 windows - `build_windows.py`

`build_windows.py` runs a cheap trigger (20 Hz norm crosses 1.6 g) and cuts 3 s windows (1 s before, 2 s after,
100 Hz, 3 axes, g). It currently reads simulated falls only (`--sim-n 300`). Labels: fall / non-fall / ignored.
Non-fall windows need a licensed dataset (e.g. SisFall) or our own ADL recordings; `windows_from(x_g, fall_interval)` takes any (N,3) array in g at 100 Hz.


## Stage-1 check on public real data - `public_stage1.py`

Raw SisFall (waist, CC BY) and MHEALTH (chest, CC BY 4.0) are not in the repo; point the script at the unpacked folders:
`python3 public_stage1.py --sisfall <SisFall_dataset> --mhealth <MHEALTHDATASET>` -> `results/public_stage1.txt`.
It counts stage-1 triggers (20 Hz norm crossing 1.6 / 1.9 / 2.5 g, 1 s refractory) per hour of each activity, and the share of SisFall falls whose peak passes.
A trigger is a call to stage 2, not an alarm. Stage 1 passes 97-100 % of SisFall falls; running, jogging and jumping trigger about once per second
(that is the hard negative stage 2 must reject). Waist (SisFall) is not chest: walking gives far more triggers at the waist than on the chest (MHEALTH).


## Stage 2 baseline on public data - `build_public_windows.py`, `window_baseline.py`

`build_public_windows.py --sisfall <dir> --mhealth <dir> --sim-n 300` cuts 3 s windows at every stage-1 trigger (1.6 g) from raw SisFall (waist),
MHEALTH (chest, non-falls only) and simulated falls (back sensor). SisFall has no impact labels: in each fall trial the highest-peak trigger
is labelled fall, the others are ignored (heuristic). `window_baseline.py windows_public.npz` trains orientation-free features with logistic
regression and boosted trees on SisFall train subjects and tests on 13 held-out SisFall subjects; output in `results/window_baseline.txt`.
Findings at stage-1 1.9 g: real-trained model AUC 0.987 (93 % of falls at 1 % false triggers). Sim falls + real ADL with logistic regression
AUC 0.979 (87 %), but boosted trees on sim falls collapse (36 %) because the sim peaks are not calibrated. Adding sim to real data changes nothing.
