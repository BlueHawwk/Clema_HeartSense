# Data

Original recordings of the vest, stored **exactly as delivered** (ZIP archives, never modified). Every archive is listed with its SHA-256 in [`SHA256SUMS`](SHA256SUMS) and described in [`manifest.csv`](manifest.csv).

```
sha256sum -c SHA256SUMS          # Linux / Git Bash, run inside data/
```

To work with the data, extract them into the research folder (checksums of every CSV are verified):
```
python research/scripts/unpack_data.py
```

## Format
CSV, one line every 2 ms (500 Hz), acceleration in m/s². Columns `t_us, c1x c1y c1z, c2x c2y c2z, dx dy dz, bx by bz` = chest-1, chest-2, chest-3 (formerly "device"), back; see [`docs/hardware.md`](../docs/hardware.md). `0.000` on all three axes of a sensor = the sensor was missing. Further columns, depending on the recorder version: `label` (activity key), `polar_bpm` (Polar H9 strap, about 1 value/s), `sec`, `pc_time` (Unix time of the PC), `recording`, gyroscope (R03 only), `filter_hr_scg3/4` (outputs of an old algorithm, R05). The research loader (`research/src/data/loader.py`) reads all six schema variants.

## Recordings
| ID | Archive | Date | Hardware | Activity | Duration | Polar [BPM] |
|---|---|---|---|---|---|---|
| R01 | walking_realtime_with_polar.zip | 2026-11-17 | ±2 g, over shirt | walking | 16.0 min | 83–103 |
| R02 | moving_with-polar_higher_bpm.zip | 2026-11-24 | ±2 g, over shirt | marching | 12.4 min | 91–165 |
| R03 | walking+marching_with_polar.zip | 2026-11-26 | ±2 g, over shirt | walking, marching | 10.9 min | 102–165 |
| R04 | marching_low_filters.zip | 2026-11-27 | ±2 g, over shirt | marching | 12.1 min | 93–132 |
| R05 | barkin_high_bpm_with_polar_and_filter.zip | 2026-12-01 | ±2 g, over shirt | unknown, high HR | 8.1 min | 123–167 |
| R06 | fast_walking_high_bpm.zip | 2026-12-03 | ±2 g, over shirt | fast walking, marching, stand/sit | 11.7 min | 107–165 |
| R07 | sitting.zip | 2026-12-03 | ±2 g, over shirt | sitting | 21.8 min | 71–103 |
| R08 | standing.zip | 2026-12-03 | ±2 g, over shirt | standing | 16.9 min | 71–110 |
| R09 | walking_diff_her_stabilization.zip | 2026-12-03 | ±2 g, over shirt | walking | 17.9 min | 83–123 |
| R10 | walkingBetterStablDiffHear.zip | 2026-12-03 | ±2 g, over shirt | walking | 6.9 min | 79–129 |
| R11 | newDiffMovStabilization.zip | 2026-12-04 | ±4 g, on body | walking + pauses | 7.5 min | 80–122 |
| R12 | newDiffMovWithoutStab.zip | 2026-12-04 | ±4 g, on body | walking + pauses | 5.7 min | 74–118 |
| R13 | newWalkHighBpmFastWalkEndStab.zip | 2026-12-04 | ±4 g, on body | walking → fast walking | 6.2 min | 90–138 |
| R14 | newSittingStab.zip | 2026-12-04 | ±4 g, on body | sitting | 6.7 min | 78–97 |
| R15 | newStandingStab.zip | 2026-12-04 | ±4 g, on body | standing | 6.2 min | 82–108 |
| R16 | newLastMovFasterStab.zip | 2026-12-04 | ±4 g, on body | fast walking | 2.8 min | 98–120 |
| R17 | live_session_2026-12-07.zip | 2026-12-07 | ±4 g, on body (chest-3 firmware) | mixed, live test | 15.5 min | 75–149 |

Total ≈ 3 h 5 min. The recordings come from 3 different people; which recording belongs to whom is not known.

`live_session_2026-12-07.zip` was delivered as `caldulation hr live.zip` and renamed only. Besides the raw stream used as R17 (`raw_20261207_211142.csv`) it contains a 26 s aborted start (`raw_20261207_210850.csv`) and the per-second outputs of the live app at that time (`hr_*.csv`).

Per-segment activity labels of the mixed recordings: `research/data/metadata/activity_intervals.csv`. Full inventory and quality notes: [`research/data/DATA_INVENTORY.md`](../research/data/DATA_INVENTORY.md).

## Adding a recording
1. Record with `python live/live_hr.py COM7 --polar --raw` (the raw file has the research format).
2. Zip it, add the archive here, append its line to `SHA256SUMS` and `manifest.csv`.
3. Register it in `research/data/original_inventory/recordings_manifest.csv` (next free `Rxx`), then run `python research/scripts/unpack_data.py`.
