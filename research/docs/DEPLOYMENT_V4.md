# DEPLOYMENT_V4: HR engine for a new person (historical; superseded by the v6 live engine in `../live/`)

**Code:** `src/engine/hr_engine.py` (class `HREngine`, configuration `Config`). Template constant: `models/best_models/scg_template_v4_generic.npy` (175 × 3 float32).
**Tool:** `scripts/hr_live.py` (replay a CSV in any of the 6 formats, or live from a COM port; live needs `pip install pyserial`).

## Properties
- **Causal, streaming.** Input is chunks of firmware rows (500 Hz), output every 1 s after a 10 s warm-up.
- **No Polar and no training on the user.** The only element derived from data is the shape of the generic SCG template (mean of 9 recordings; similarity to the mean 0.76–0.96, except R03).
- A missing sensor or dropout (`0.000`) is handled as missing data. A hole > 0.1 s restarts the state.
- Every second returns `hr`, `conf`, `reliable`, `source` (`scg` / `activity`), `motion`, `cadence`, `dominance`.
- **UI rule: show the HR only when `reliable`.** Otherwise show "--" or the last reliable reading with its age.

## Verification (`experiments/runners/verify_engine.py`, `coldstart.py`)

| | Sitting | Standing | Walking | Marching | Walk fast |
|---|---|---|---|---|---|
| Engine, all seconds, MAE | 2.0 | 2.6 | 3.6 | 13.6 | 18.9 |
| Engine, `reliable` only: coverage | 93% | 94% | 64% | 11% | 6% |
| Engine, `reliable` only: MAE | **1.7** | **2.1** | **1.9** | 11.5 | 15.1 |
| Cold start: time to the first reliable reading (median) | 14 s | 14 s | 27 s | 52 s | 66 s |
| Cold start: "locked" after 90 s (error > 10) | 0% | 0% | 8% | 40% | 100% |

- Agreement engine ↔ batch v4: 94.4% of seconds within ±1 BPM.
- Flag safety: after warm-up only 8.6% of the seconds with an error > 10 BPM carry the `reliable` flag. That is 0.7% of the time while walking and 1% while sitting.
- Faster tracker escape variants (`mix_move` 0.03 / 0.06, prior N(100, 40)) do not improve the results significantly, so the defaults were kept.

## Computational cost (per second of signal)

| Block | Operations |
|---|---|
| Band-pass filters 2 × 4 z axes + motion 4 × magnitude (order-4 biquads) | ~24 k biquads ≈ 0.12 M MAC |
| Matched filter 3 channels × 175 taps × 500 Hz | 0.26 M MAC |
| ACF 9 channels × 500 samples × lags up to 150 (direct) | 0.68 M MAC |
| Motion spectrum (Goertzel 161 bins × 4 × 500) or FFT 4096 × 4 | 0.3 M |
| 2 HMM trackers (161 states, Gaussian kernel) | < 0.01 M |
| **Total** | **≈ 1.4 M MAC/s**, i.e. < 2% of an ESP32 CPU (240 MHz, FPU) |

**RAM:** envelope buffers 9 × 500 + motion 4 × 500 floats (26 kB), template and FIR history (~4 kB), trackers (~2 kB). Total **≈ 35 kB**. Fits an ESP32 (320 kB) and an STM32F4 (≥ 128 kB). v6 uses 31 envelope channels instead of 9 (≈ 80 kB, ≈ 3 M MAC/s).

Python reference: 5.3 ms per second of signal on a PC.

## Next deployment steps
1. Port to C (float32) with a comparison test: the same CSV → C vs Python, target ±1 BPM in > 99% of seconds.
2. On the ESP32, compute once per second in a separate FreeRTOS task; the 500 Hz acquisition stays unchanged.
3. A hardware change (±4 g, contact pressure) requires re-checking the template (done for the 2026-12-04 hardware: no change needed).
