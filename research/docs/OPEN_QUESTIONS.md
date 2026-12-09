# Open questions and missing information

Written during the audit (2026-12-04). Priority: **A** = affects the validation methodology, **B** = affects interpretation, **C** = housekeeping. Answers received later are marked **→**.

## Data and participants
1. **[A] Do all recordings come from one person?** Is "barkin" (R05) the name of another person? This decides whether cross-person validation is possible.
   **→** The recordings come from 3 different people; the recording → person mapping is unknown.
2. **[A] Is the 10-minute sitting recording from the README available** (and other recordings that were not delivered, e.g. `scg_data_*` / `scg_hr_*`)?
3. **[A] What does "marching" mean?** Marching in place, high-knee marching, or something else?
4. **[B] What does R05 ("barkin_high_bpm") contain?** Which activity, was there prior exercise?
5. **[B] What do "diff_her_stabilization" (R09) and "BetterStablDiffHear" (R10) mean?** Different mounting or stabilisation of the vest, a different belt?
6. **[B] The "none" part of R06:** is it fast walking? What does the `stand_sit` label mean?
7. **[B] Sensor placement:** where exactly are chest-1, chest-2, device and back? Did the positions change between sessions? Through the shirt or on the skin?
   **→** Through the shirt until 2026-12-03; from 2026-12-04 all sensors are on the body (see `../../docs/hardware.md`).
8. **[B] Why did the back sensor disappear on 2026-12-03?** Failure, disconnection, deliberate 3-sensor configuration?
   **→** Wiring problem; fixed for the 2026-12-04 recordings.

## Reference
9. **[A] How was the Polar recorded?** Which program (`record_4.py`?), BLE HR Measurement at 1 Hz? Can **RR** intervals or ECG from an H10 be obtained? RR would allow evaluating beat detection and estimating the delay.
   **→** Polar H9, no RR available.
10. **[B] Was the Polar put on before the recording?** Empty values in the first 20–64 s suggest BLE connecting during the recording.

## Code and firmware
11. **[B] Where are** `live_scg_4.py`, the firmware with the gyroscope (R03) and the recorder that adds `pc_time` and `recording`?
12. **[C] Was ±4 g tested in the marching recordings?** All data indicate ±2 g (rare clipping).
   **→** ±4 g is used from 2026-12-04 on (`firmware/esp32_4_sensors`).

## Deployment goals and constraints
13. **[A] Target platform of the estimator:** PC/phone (any complexity) or ESP32 (CPU and RAM limits)? This decides whether deep learning is a realistic candidate.
   **→** ESP32/STM or PC. The live version runs on a PC (`live/`); deep learning was dropped.
14. **[A] Acceptable output latency** (e.g. ≤ 5 s, ≤ 10 s)? Is non-causal (offline) processing acceptable?
15. **[A] Target success thresholds** (proposal in `RESEARCH_PLAN.md`, section 5).
16. **[A] Are new recordings possible?** In particular: a second sitting and standing recording, other people, RR from the Polar, ±4 g, a synchronisation marker (a series of taps on a sensor at the start). Without new recordings sitting and standing have no independent test.
   **→** New recordings R11–R16 (2026-12-04) and a live session R17 (2026-12-07) were added.
