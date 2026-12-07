# Folder layout
- Python files sit next to each other on purpose (they import `fall_detect`). Run them from this folder.
- `firmware/4_sensors_fall/4_sensors_fall.ino` : open this file in the Arduino IDE (the .ino must stay in a folder of the same name).
- `results/` : output CSVs. The scripts write to the current folder, move the new CSVs here by hand.
- `data/` : put KFall and own recordings here. It is ignored by git.
- Install: `pip install -r requirements.txt`

# Fall detection (first draft)

Files
- `fall_detect.py`      streaming threshold detector (impact -> posture change -> inactivity), all thresholds are literature placeholders
- `test_synthetic.py`   logic test on made-up signals (not an accuracy test): `python3 test_synthetic.py`
- `eval_adl.py`         false-alarm check on our walking/marching recordings: `python3 eval_adl.py <folder with csv files>`
- `adl_false_alarm_report.csv`  output of the above
- `kfall_events.py`, `kfall_feature_study.py`  posture-change study (needs `scikit-learn`): run `python3 kfall_events.py <root>` then `python3 kfall_feature_study.py <root>`
- `eval_kfall.py`       evaluation on the KFall dataset (5075 trials, 32 subjects): `python3 eval_kfall.py "<KFall Dataset/KFall Dataset>"`
- `kfall_results.csv`    output of the above (threshold sweep)
- `4_sensors_fall.ino`  copy of 4_sensors.ino with the accelerometer range set per sensor (back = +-16 g, others +-2 g). Not compiled or flashed yet.

Not done / open
- Never run on a real fall. Thresholds (0.6 g free fall, 2.5 g impact, 50 deg posture, 2 s inactivity) are untuned for chest/back placement.
- KFall evaluated (see below). SisFall not evaluated yet (zip is 585 MB, above the 400 MB per-file transfer limit from the PC).
- A vest dropped on the floor is detected as a fall (needs a "worn" check, e.g. SCG present or chest/back sensors agreeing).
- Our recordings are +-2 g: impacts above 2 g per axis are clipped, so real marching/walking peaks are unknown.

KFall result (impact > 2.5 g, posture change >= 50 deg, 2 s inactivity), 5075 trials, 32 subjects
- Level 1 (impact + posture change): 98.1 % of falls, 5 false alarms in 2729 ADL trials (99.8 % specificity)
- Level 2 (+ 2 s inactivity): 80.3 % of all falls (the trial must run >= 3 s after the impact; 89.9 % of those that do, measured with the 30 deg setting), 0 false alarms
- Events are time-stamped at the impact; the alert itself comes 1 s (level 1) / 3 s (level 2) later. Post-impact detection, no lead time.
- The posture threshold was raised from 30 to 50 deg after a subject-wise study (tune on 22 subjects, test on 10; `kfall_events.py`, `kfall_feature_study.py`):
  false alarms came from sitting on the floor, dropping back into a chair and lying down on a bed (posture change 35-37 deg median, falls end near 89 deg).
  40-60 deg is a plateau (sensitivity unchanged, 11 -> 5 false alarms); above 64 deg sensitivity starts to drop (92.5 % at 75 deg).
  A tilt-SPEED rule (`min_tilt_rate_dps`, off by default) separated less well (AUC 0.96 vs 0.98 for the angle) and adds nothing once the angle threshold is raised.
- Caveats: simulated falls on a mattress by young subjects, IMU at the lower back at +-16 g; chest placement and real falls will be harder
  (KFall authors saw specificity fall to 73 % on real FARSEEING falls). A fall that ends sitting up (< 50 deg) would be missed.
  The 50 deg value was chosen on KFall, so the held-out result is a fair check of the method but not of KFall-independent behaviour.
