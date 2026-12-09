# Audit of the previous repository

Audit date: 2026-12-04. Scope: the whole `Clema_HeartSense-main/` folder (14 files, 132 MB). The originals **were not modified**; the archives were extracted as copies into the research data folder.

## 1. Structure of the old repository

| File | Size | Role |
|---|---|---|
| `README.md` | 3 KB | prototype documentation (see discrepancies below) |
| `live_scg_3.py` | 33 KB | live HR estimator + replay. **Does not compile** (unclosed docstring on line 1, `SyntaxError`); kept in `legacy/original_files/` |
| `4_sensors.ino` | 6 KB | ESP32 firmware (±2 g), now in `firmware/archive/4_sensors_v1_2g.ino` |
| `4503_LSM6DS3TR-C_datasheet (1).pdf` | 1.5 MB | sensor datasheet |
| 10 × `*.zip` | 5–20 MB | 10 CSV recordings (+1 PNG with a filter comparison), now in `data/recordings/` |

It was not a Git repository (no change history), and had no hidden files or result folders. The `scg_data_*.csv` / `scg_hr_*.csv` files described in the README **do not exist** under those names. The recordings have descriptive names and different column schemas.

## 2. README vs code vs data

| README claim | Actual state | Conclusion |
|---|---|---|
| CS mapping: chest-1=17, chest-2=4, device=5, back=16 | matches `4_sensors.ino` of that time | confirmed (the 2026-12 firmware uses chest-2=5, chest-3=4) |
| Columns `t_us,c1x..bz`, m/s², 500 rows/s | matches the firmware and data (dt = 2 ms in > 99% of rows) | confirmed |
| Reading at 6.66 kHz, averaging to 2 ms | `CTRL1_XL=0xA0` (ODR 6.66 kHz, ±2 g), mean of ~13 samples per row | confirmed; the averaging is a boxcar filter + decimation (weak anti-aliasing) |
| A missing sensor prints `0.000` | firmware: 0 when `sensorUp=false` or `cnt=0`; 0x00/0xFF frames are rejected | **zeros = missing marker**, not a measurement |
| Settings `HR_SENSORS`, `CADENCE_SENSORS` | **do not exist** in `live_scg_3.py` | the README describes a different code version |
| `live_scg_3.py` logs `scg_data_*` with `polar_bpm` | in the code the Polar value is entered **manually** (key H) | the recordings have a Polar value every ~1 s, so they come from another (BLE) recorder |
| Firmware "for record_4.py" | `record_4.py` is not in the repo | the recording tool is missing |
| — | 1 recording has 12 gyroscope columns, the firmware has the gyro disabled | another firmware version existed |
| — | columns `filter_hr_scg3/4`, PNG "live_scg_4 (half-rate fix + faster tracker)" | a `live_scg_4.py` existed but is not in the repo |
| Results: walking 16 min, sitting 10 min | walking R01 exists (~16 min, 2026-11-17). No 10-minute sitting (`sitting.csv` = 22 min, 2026-12-03) | the README sitting recording was probably not delivered |

## 3. Material found

- **10 recordings** (R01–R10), in total **8082 s ≈ 2 h 15 min** of rows (without holes). Details in `data/DATA_INVENTORY.md`.
- **HR reference:** `polar_bpm` column in all 10 recordings (Polar, integer BPM, updated ~1 s, range 71–167 BPM).
- **Previous results:** `filter_hr_scg3`, `filter_hr_scg4` in R05; plot `marching_low_filters.png` (R04: live_scg_3 MAE 16.6 BPM, live_scg_4 MAE 11.7 BPM).
- **Duplicates:** none (SHA-256 of all 11 extracted files unique; time ranges do not overlap).
- **Checksums:** `data/original_inventory/file_checksums.csv` (originals + copies + CRC32 from the archive).

## 4. Six CSV schema variants

| Schema | Recordings | Features |
|---|---|---|
| A `t_us,…,label,polar_bpm,sec` | R01 | 8 rows with two `t_us` glued together (lost `\n`) |
| B `t_us,sec,…,label,polar_bpm` | R02, R04 | values without leading zeros (e.g. `2.84`) |
| C B + 12 gyro columns | R03 | the only recording with a gyroscope |
| D B + `filter_hr_scg3/4` | R05 | outputs of the previous filters |
| E `recording,t_us,sec,…` | R06 | 2 sub-recordings in one file, separated by an 89.8 s hole |
| F `t_us,…,label,polar_bpm,pc_time` | R07–R17 | PC time (epoch). ESP–PC drift < 0.06 s / 20 min |

## 5. Main quality problems (details in DATA_INVENTORY)

1. **The `back` sensor is unreliable** on the old hardware: completely absent in R09 and R10, absent 89% of the time in R08, and with repeated zeros elsewhere (up to 18% of the time in R04).
2. **Activity labels are sparse:** reliable segments only in R01, R02, R03 and R06. Elsewhere the activity comes only from the file name.
3. **Holes in the data:** R01 (4 segments), R02 (114.6 s hole), R06 (89.8 s). Small gaps of 4–20 ms occur in all files (R03: 3470 rows).
4. **±2 g clipping:** rare (max 514 rows, back in R04) but present in marching.
5. **The Polar starts late** in R07–R10 (20–64 s of empty values at the start).

## 6. Compute resources

Local Windows 10, 12 CPU threads, 32 GB RAM, **NVIDIA RTX 2060 6 GB**. Python 3.14, numpy 2.4, scipy 1.17, pandas 3.0.
