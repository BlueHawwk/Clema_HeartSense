# Analysis of the old pipeline: `live_scg_3.py` + `4_sensors.ino`

## 1. Firmware (`4_sensors.ino`, now `firmware/archive/4_sensors_v1_2g.ino`)

- Software SPI (bit-bang) on shared SCK/MISO/MOSI = 18/19/23 with separate CS lines. `WHO_AM_I = 0x6A`, reset, BDU, gyro OFF, `CTRL1_XL = 0xA0` (6.66 kHz, ±2 g, 0.598 mm/s² per LSB).
- The loop polls each sensor's `STATUS_REG` and accumulates new samples. Every 2000 µs it prints the mean of the period. This is a ~13-sample boxcar filter and a 6.66 kHz → 500 Hz decimation. The transfer-function zeros fall at multiples of 500 Hz, so the anti-aliasing is weak. The band up to 250 Hz is available.
- `t_us` is the **scheduled time** (`nextOut - startUs`), not the actual read moment. uint32 wraps after ~71.6 min.
- `0.000` means: the sensor is `LOST` (5 bad frames in a row) or there was no new sample in the window. **Zeros are a missing-data marker.** Lost sensors are re-detected every ~10 s.
- `#` messages (LOST/back) **are not stored** in the CSV data; the sensor state has to be reconstructed from the zeros.

## 2. HR estimator (`live_scg_3.py`)

Structure (causal processing, 10 s window, output every 1 s):

1. **Parsing:** rows with |a| > 41 m/s² are rejected. Holes > 0.1 s are detected and followed by a full reset of the filters and tracker.
2. **Zeros:** replaced by the last good value (sample-and-hold) per sensor.
3. **RLS preview:** 5–25 Hz, 6 taps, λ = 0.998, references = the other sensors, adaptation only while moving. **Not used for HR.**
4. **HR:** order-4 Butterworth 20–60 Hz on all 12 axes. For each axis: ±4·MAD clipping, 60 ms RMS envelope, decimation to 100 Hz, cap at 3× the median, 1 s detrend, autocorrelation (FFT, unbiased). Mean ACF over the axes.
5. **Score** on a 40–150 BPM grid in 0.5 steps: `0.75·ac(T) + 0.25·max(ac(2T),0)`.
6. **Cadence penalty:** cadence from the reference ACF at 0.8–4 Hz. The score is lowered by 0.3·strength within ±6% around 0.5×, 1× and 2× the step rate.
7. **HMM tracker** (forward filter): Gaussian transition σ = 1 BPM/s + 0.002 mixing, likelihood exp(2·score), prior N(80, 25). "Locked" when ≥ 50% of the mass is within ±3 BPM.
8. **Quality gate:** a 5 s mean of max(score) < 0.10 marks the output as "unreliable". `HOLD_LAST_GOOD` then shows the last good value.

## 3. Strengths (worth keeping)

- The 20–60 Hz band and the energy envelope, i.e. the rhythm of valve "clicks" instead of the raw waveform. This is the envelope-analysis approach from machine diagnostics and is robust to low-frequency motion.
- Robust statistics (MAD clip, envelope cap) limit single foot strikes.
- Averaging the ACF over many axes is a simple multichannel fusion.
- A Bayesian tracker on a BPM grid with mixing (escape from a wrong lock).
- Reset after holes, causal processing (deployable on the device), explicit confidence.

## 4. Weaknesses and bugs

| # | Problem | Effect |
|---|---|---|
| 1 | The file has a `SyntaxError` (docstring without `"""`) | the code in the repo does not run without a fix |
| 2 | `BPM_MAX = 150`, while the data reach 167 | for R02, R03, R05 and R06 the true HR is sometimes outside the grid. On R05 the filters have MAE 35–55 BPM |
| 3 | Prior N(80, 25) and σ = 1 BPM/s | slow tracker, cannot follow HR changes under exercise |
| 4 | The envelope ACF is octave-ambiguous: S1/S2 gives a peak at T/2, and the ac(2T) term promotes sub-multiples | half and double HR errors (PNG: "half-rate fix" in v4; R04: jump to ~55 BPM at HR 128) |
| 5 | The cadence penalty removes HR close to the cadence | while walking HR ≈ cadence (100–130/min) is **common**, and the penalty then removes the true HR |
| 6 | Zeros replaced by the held value | steps at the gap edges create broadband impulses in 20–60 Hz |
| 7 | The references (RLS) do not affect the HR | motion information from device and back is unused (except for the cadence penalty) |
| 8 | 10 s window, output at the window end | ~5 s delay relative to the Polar; no lag compensation in the evaluation |
| 9 | `HOLD_LAST_GOOD` included in the metrics | error computed also on held values; no coverage reported |
| 10 | Parameters chosen on the test data | the README results are optimistic (overfitted to 2 recordings) |
| 11 | 4–20 ms gaps treated as continuous | small phase shifts (negligible for ACF, relevant for beat detection) |
| 12 | A fixed 20–60 Hz band for all people, activities and sensors | it was never checked where the cardiac energy actually is |

## 5. Reproducibility

- After adding the missing `"""` (one line, no logic change) `live_scg_3.py` runs in replay mode on all 10 recordings. It needs schema mapping: the replay takes the first 13 columns, which is **wrong for R06** (`recording` is the first column) and for the schemas with `sec` in 2nd position (R02–R05). The reproduction therefore uses the common loader to feed columns in the firmware format; this difference is documented.
- The README results (4.3/3.6/1.1/2.8 BPM) probably **cannot be reproduced exactly**:
  - the code has no `HR_SENSORS`, so it is a different version;
  - the 10-minute README sitting recording is not in the data;
  - `live_scg_4` does not exist in the repo.

  Partial verification is possible on R01 (probably the README walking recording).
- Historical results for comparison: R04 (PNG: v3 16.6 BPM, v4 11.7 BPM). R05: `filter_hr_scg3` MAE 55.4 BPM, `filter_hr_scg4` MAE 34.9 BPM, ±5 BPM in only 10–15% of seconds (computed from the file's columns).

## 6. Baseline reproduction plan

1. `legacy/live_scg_3_fixed.py`: copy with one syntax fix (diff stored).
2. Loader → 13-column firmware stream for each schema; replay per segment from `segments.csv`.
3. Metrics per recording and activity (MAE, RMSE, bias, ±5/±10 BPM, coverage, "locked"), with lag 0 and with a lag chosen on validation.
4. Variants: v3 as is; v3 with `BPM_MAX = 200`; sensors {all, chest-1 + chest-2, chest-2}, i.e. the README configurations.
5. Output in `results/baseline/legacy_reproduction.md` + `legacy_metrics.csv`.
