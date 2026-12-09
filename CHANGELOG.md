# Changelog

## Unreleased: live 1.1.0, algorithm v6.1, research iterations 6–7
- **v6.1** (live engine and `research/src/bench/v61.py`): an 8 s window for 10 s after a change of motion; live session 4.06 → 3.84 BPM, other recordings unchanged. New output field `short_window`; new unit test. Streaming = batch (E46).
- Reliability study (iteration 7): no rule marks more time reliable at the same accuracy; the reliable flag is unchanged.
- `docs/roadmap.md`: where there is room to improve (measured sensor SNR, gyro probe on R03, accelerometer comparison, prioritised algorithms and recordings).
- Sensor-count study (`sensor_subsets.py`): chest-1 + chest-3 is within 0.15 BPM of the 3-sensor v6 on all data; a single sensor loses up to 1.3 BPM live.
- Back sensor revisited on R01–R17 (`f42_back_sensor.py`, `back_sensor_study.py`): six uses of the back, none improves v6; the 3-sensor configuration stays. (2026-12-09)
- Full re-implementations of all literature methods from the research review: 30 files and 44 variants in `research/src/full/`.
  - Each method is evaluated with its own published pipeline and with the v6 decision tail.
  - Fidelity audit and results are in `research/docs/FULL_IMPLEMENTATIONS.md`.
- No method beats v6. v6 is unchanged.
- Corrected an earlier description of Zhu 2014: the paper fuses cepstra by maximum and has no dynamic channel selection.

## 1.0.0 — 2026-12-09
First public structure of the project.

### Live app (`live/`)
- Streaming heart-rate engine v6 (SQI channel switching, matched filter, step-rhythm penalty, HMM tracking); same accuracy as the research implementation (1.99 vs 2.01 BPM).
- Steps per minute and activity recognition (sitting / standing / walking / fast walking) with a posture reference learned while walking.
- Live window with HR, confidence, activity, steps, sensor status and an optional Polar strap over Bluetooth.
- Ctrl+C or closing the window writes a per-second session CSV; `plot_session.py` turns it into a figure.
- Replay of any recording, raw-stream capture (`--raw`), handling of lost lines, gaps and the ESP32 timer wrap.
- Unit tests (synthetic signals + an optional check on a real recording).

### Firmware (`firmware/`)
- ±4 g range, slot 3 renamed chest-3, CS pins chest-2 = GPIO5, chest-3 = GPIO4.

### Data (`data/`)
- 17 original recordings (R01–R17) with manifest and SHA-256; R17 is the live test of 2026-12-07.

### Research (`research/`)
- Audit of the previous code, ~50 methods benchmarked, parameter optimisation (no robust gain), evaluation on the new hardware (2.07 BPM vs 10.1 for the old algorithm) and the live session.
- All documentation translated to English.

## 0.x — before 2026-12
- `live_scg_3.py` prototype and ±2 g firmware (kept in `research/legacy/` and `firmware/archive/`).
