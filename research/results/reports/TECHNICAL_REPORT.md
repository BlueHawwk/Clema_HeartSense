# Technical report: HR from 4 LSM6DS3TR-C accelerometers

Started 2026-12-04, last update 2026-12-09. All numbers can be reproduced with the scripts in `experiments/runners/`. Run history: `experiments/history/registry.csv`.

# ITERATION 1 (2026-12-04)

## 1. Answers to the spec questions (section 16)

| Question | Answer |
|---|---|
| Was an HR estimate obtained? | **Yes.** New estimator SCT-ACF v1 (`src/methods/spectral_tracker.py`, configuration `experiments/configs/final_sct.json`) |
| Was it verified against a reference? | Yes, Polar (1 Hz, integer BPM, lag −3 s frozen before tuning). Protocol: nested leave-one-session-out on 6 DEV sessions + a **closed test** (R05, R10) run once |
| Results per activity | table in section 2 |
| Hardest activity | fast walking (MAE 21 BPM), then marching (14) and "stand_sit" transitions (21) |
| Best sensors and axes | **z axes** (perpendicular to the chest) of chest-1, chest-2 and device; bands 20–60 + 30–80 Hz. The back sensor is not needed, so the system works on 3 sensors |
| Does sensor fusion help? | yes: mean ACF of the z axes of several sensors. Fusing all axes or the norm hurts during movement |
| Adaptive vs one model? | Light adaptation (tracker dynamics and cadence penalty gated by the motion level from the signal) beats the ungated version. Separate per-activity models are not needed. The activity label is not an input |
| Useful methods from other fields | envelope analysis and ACF (bearings), YIN and subharmonic summation (speech pitch), penalty on interferer harmonics (PPG: SpaMA/JOSS, radar) |
| Not useful | step template (gearboxes / MRI), RLS/NLMS with references, suppression with the reference spectrum, offline Viterbi, GBM candidate ranking |
| Limitations | section 5 |

## 2. Results

### 2.1 Closed test (sessions not seen during design)

| Recording | Activity | s | SCT-ACF MAE | ±5 BPM | ±10 BPM | r | Legacy v3 MAE |
|---|---|---|---|---|---|---|---|
| R10 (S08) | walking | 388 | **3.0** | 88% | 95% | 0.90 | 21.1 |
| R05 (S05) | unknown, HR 123–167 | 475 | **5.0** | 81% | 88% | 0.44 | 55.3 |

### 2.2 DEV, nested LOSO (parameters chosen without the tested session), E08

| Activity | s | MAE | ±5 BPM | notes |
|---|---|---|---|---|
| Sitting | 1242 | **2.1** | 91% | legacy (tuned in-sample) 2.0 |
| Standing | 992 | **3.0** | 87% | legacy 2.5 |
| Walking | 2259 | **3.2** | 82% | legacy 15.9 |
| Marching | 1875 | 14.4 | 30% | legacy 31.6 |
| Walk fast | 377 | 21.4 | 11% | legacy 40.4 |
| Stand_sit | 240 | 21.4 | 33% | legacy 65.8 |

The sitting and standing results come from one session (S07) and needed confirmation on more recordings (done later on R14 and R15).

### 2.3 Abstention: error vs coverage (`results/reports/coverage_curves.csv`)

| Coverage | Sitting | Standing | Walking | Marching | Walk fast |
|---|---|---|---|---|---|
| 100% | 2.1 | 2.8 | 3.1 | 14.0 | 21.4 |
| 80% | 1.4 | 2.0 | 2.7 | 12.3 | 19.5 |
| 50% | 1.0 | 1.5 | 2.1 | 8.8 | 15.3 |

The confidence (posterior mass within ±3 BPM) orders the errors well at rest, walking and marching. It does not for fast walking: the estimator is "confident" on the step rhythm.

## 3. Algorithm SCT-ACF v1 (causal, output every 1 s, 10 s window)

1. Bands 20–60 and 30–80 Hz: order-4 causal Butterworth (sosfilt). z axes of the sensors with data. Firmware zeros → missing data (not a held value).
2. RMS envelope 40 ms, decimation 500 → 50 Hz. Cap at 3×median, 1 s detrend.
3. Unbiased ACF per channel. Score(T) = 0.5·ac(T) + 0.5·max(ac(2T), 0) − 0.3·max(ac(T/2), 0) (SHS + YIN). Mean over channels.
4. Motion level and dominant motion rhythm from the 0.7–4 Hz band of the acceleration magnitude. When motion > 0.3 m/s², score −0.7 within ±10% around ½, 1 and 2× the motion rhythm.
5. HMM tracker on a 40–200 BPM grid: drift σ = 1.5 BPM/s at rest and 3 BPM/s while moving, mix 0.01, emission exp(score), prior N(90, 30). Output = MAP, confidence = mass within ±3 BPM.

**ESP32/STM32 deployment:** 8 channels × 4 biquad sections at 500 Hz (~16 k biquads/s), buffer of 8 × 500 envelope samples (16 kB float), direct ACF for lags 15–150 (~0.6 M MAC/s), 161-state tracker with a Gaussian kernel once per second. Fits an ESP32 and an STM32F4 with a large margin. No ML dependency.

## 4. Course of the research (summary)

- **F2:** the legacy reproduction confirmed the README: R01 4.2 vs 4.3 BPM; R04 16.6 = PNG 16.6. Details: `results/baseline/legacy_reproduction.md`.
- **F3:** the heart is clearly visible at rest (10–30 / 20–60 Hz). While walking it is weak, and during fast movement practically absent, even after 60 s averaging.
- **E01–E02:** the envelope spectrum (argmax) is worse than the ACF, even at rest; impulsive beats spread the energy over harmonics.
- **E03:** ACF in the new framework. z axes only gave the largest gain while walking.
- **E04–E05:** SHS/YIN on the ACF + cadence penalty with a motion gate.
- **E06:** GBM candidate ranking (LOSO) is worse. Hypothesis rejected.
- **E07–E08:** nested LOSO, 10 s window chosen (6 s worse, 14 s similar).
- **E09:** configuration frozen → test.

## 5. Limitations and risks

1. **3 people, recording → person mapping unknown.** The split is by session, not by person, so generalisation to new people is not measured directly.
2. Sitting and standing: only one session (on the old hardware).
3. The Polar is a 1 Hz reference, averaged by the device, without RR. The −3 s lag is common for all recordings.
4. Fast walking and marching with HR > 120: the estimator often picks the motion rhythm or a combination of it. **The output is not usable without abstention.** Probable physical cause: weak contact through the shirt (H16).
5. The activity in R05 is unknown. Labels in many files come only from the file names.
6. By design the cadence penalty cannot separate an HR equal to the step rhythm (~4% of walking seconds in DEV).

## 6. Recommendations (at the time)

1. **Deploy SCT-ACF v1** for rest and walking. Show the result with a confidence flag. At low confidence return "no reliable HR" instead of holding an old value.
2. **Hardware:** better contact of the chest sensors (R09 and R10 with "better stabilisation" are clearly better than R01 and R03 with the same algorithm). ±4 g for marching.
3. **Data:** more sitting and standing sessions, the person recorded with every file, a mixed protocol. RR is not available (H9), so the 1 Hz reference limits the accuracy.
4. **Further research:** πCA/GEVD of the channels, kurtogram, confidence calibration for fast movement (a "confident but on the cadence" detector), cepstrum. Deep learning only with a much larger data set.

---

# ITERATION 2: marching and fast walking (2026-12-04)

## Diagnosis (`results/plots/scoremap_marching.png`)
- During marching and fast walking the ACF map is completely dominated by the step rhythm (~105/min) and the double step (~52).
- v1 "sat" on the edge of the band removed by the cadence penalty. That is an artefact of the penalty, not a heart measurement.
- When the steps stop (R03 ~460 s and ~580 s, R06 560–610 s), the 150–160 heart line immediately appears clearly.

## Physics (`results/exploration/snr_floor.csv`)
- In the quietest phase of the gait cycle the background (20–60 Hz) is about 0.37 × the amplitude of the cardiac peaks at rest.
- Beat information exists, but only in short "quiet windows" (28–43% of the time).
- All extraction methods tried in this iteration failed (table below). They remove the step rhythm but do not reveal the heart line.

## Methods tried in iteration 2
| H | Method (field) | Result |
|---|---|---|
| H17 | cyclostationary normalisation of the envelope by gait phase (machine diagnostics) | T−: the steps disappear, the heart does not appear |
| H18 | masked, "slotted" ACF (astronomy, turbulence: gapped data) | T−: too few sample pairs at a beat interval |
| H19 | mutual common-mode cancellation between sensors (Wiener/LS, causal) | T−: marching worse (E12); rest worse |
| H20 | physiological prior HR_ss(intensity, cadence), ridge, in the HMM | T+ for fast walking, T− for walking with a motion gate |
| H20b | **"cadence dominance" gate**: prior only when the strongest periodicity is the gait | **T+** |
| H21 | **prior self-calibration** (personal offset from moments of reliable SCG, EMA 120 s) | **T+**: fixes the shift between people |

## Result of v3 (`experiments/configs/final_sct_v3.json`, `src/methods/physio_prior.py::estimate_v3`)
| Activity | v1 MAE | **v3 MAE** | v3 ±5 | v3 ±10 |
|---|---|---|---|---|
| Sitting | 2.1 | 2.1 | 91% | 97% |
| Standing | 2.8 | 2.7 | 87% | 96% |
| Walking | 3.1 | 3.2 | 82% | 94% |
| **Marching** | 14.0 | **11.2** | 33% | 54% |
| **Walk fast** | 21.4 | **11.2** | 32% | 51% |
| Stand_sit | 21.4 | **5.1** | 65% | 84% |

DEV with the prior trained LOSO. The v3 hyper-parameters were chosen on DEV (partly by grid search: optimistic).

**TEST (R05, R10) used 3 times in total, so it is no longer independent:** v3 R05 4.5 / R10 4.8; v1 R05 5.0 / R10 3.0.

The cost of v3 on R10 walking (+1.8 BPM vs v1) is the price of robustness in marching. The v3 variant with β_move = 1 is more conservative (DEV walking 2.8; marching 13.1; fast walking 12.8; TEST R10 3.5).

## Honest interpretation
- During marching and fast walking v3 does not measure HR from the SCG most of the time. It combines weak SCG evidence with an "HR follows intensity" model calibrated to the person. Every second has a `source` flag:
  - `scg`: measurement;
  - `activity`: the prior dominates, i.e. an estimate from the activity.
- The `activity` flag appears in 34% of marching seconds, 30% of fast walking and 71% of stand_sit.
- In fast walking the bias is −10.8 BPM, and the confidence does **not** order the errors (top 10% most confident: 15.8 BPM). The fast-walking result comes from one session and is the least certain.
- In marching abstention works: at 50% coverage MAE is 8.6 BPM.

## What could still help (recommendation at the time)
1. **Hardware** (the largest lever): contact of the chest sensors, possibly an elastic belt under the vest. ±4 g. An extra sensor at a place that feels the steps but not the heart (coherence with the chest > 0.7) as a true cancellation reference.
2. **Data:** more marching and fast-walking sessions, with the person recorded (per-person prior).
3. **Algorithm:** detection of single beats in quiet gait phases with a template learned at rest (matched filter), as an extra sparse measurement for calibration.

---

# ITERATION 3: any new person without a Polar (2026-12-04)

User requirement: the system goes to a random person, without a Polar and without learning on their data.

## 1. Which walking file is the problem (`results/tables/diag_walking_files.csv`)

| File | Diagnosis |
|---|---|
| R01 walking_realtime (11-17) | **deceptively easy**: HR almost constant (92 ± 3), the predictor "always 90" gives 3.3 BPM, algorithm correlation 0.46. The README result of 4.3 BPM on this file proved nothing |
| R03 walking+marching (11-26) | **worst data quality**: 4596 lost rows, different firmware (gyro ON), simultaneous dropouts of all sensors 1.4%. Walking: correlation 0.38 |
| R06 fast_walking (12-03) | **physiologically hardest** (HR 140, cadence 106, HR − cadence = 34). Clean data. The activity of part of the file is known only from the name |
| R09, R10 (12-03) | real tracking (r = 0.89 and 0.87 with v4), despite the missing back sensor |

## 2. Generalisation to a new person (E15, leave-one-day-out)
- **v3 (prior learned from the Polar of 3 people) does not generalise:** walking 3.2 → 6.0; fast 11.2 → 27.5; TEST R10 15.1 BPM. **Rejected for deployment.**
- A fixed prior (110) with self-calibration from the accelerometers is robust: walking 3.0; marching 14.0; fast 19.4.

## 3. New algorithms (iteration 3)
| H | Method | Result |
|---|---|---|
| E16 | YIN-CMNDF, AMDF, cepstrum, log-harmonic sum, their ensemble (z-score) | T−: all worse than the ACF; the z-score destroys the information about evidence strength |
| E17 | ACF + YIN (raw scale); "last reliable HR" prior | T−; fixed prior with self-calibration T+ |
| **H22 / E18** | **matched filter with an SCG beat template** (self-learned without a Polar; generic template = mean of other sessions) | **T+**: R09 hit rate 0.41 → 0.73; standing 2.8 → 2.3–2.6; walking 3.0 → 2.85. The generic template works as well as the personal one, so it suits a new person. Marching and fast walking unchanged |

## 4. Recommended version for a new person: **SCT-ACF v4** (`experiments/configs/final_sct_v4.json`)
v1 + matched-filter evidence (generic template, λ = 0.3) + fixed prior with self-calibration under the cadence-dominance gate. No components learned from the Polar.

| Activity | v4 MAE | ±5 BPM | r | Reliability rule (D ≤ 0.6 and conf ≥ 0.3): coverage / MAE |
|---|---|---|---|---|
| Sitting | 2.1 | 91% | 0.83 | 93% / **1.7** |
| Standing | 2.6 | 89% | 0.79 | 94% / **2.0** |
| Walking | 2.9 | 84% | 0.90 | 59% / **1.8** |
| Marching | 14.0 | 30% | 0.24 | 11% / 12.5 |
| Walk fast | 18.7 | 6% | 0.51 | 7% / 14.0 |
| TEST R05 / R10 (4th access) | 4.3 / 3.5 | 88% / 81% | | |

**Conclusion of iteration 3:** with the hardware of that time (sensors through the shirt) a reliable HR is achievable at rest and while walking. During marching and fast walking the cardiac signal in the data is too weak for a person-independent measurement; the device should then report "no reliable reading" instead of guessing. A breakthrough needs a hardware change: sensor contact, ±4 g, a reference sensor that feels the steps but not the heart.

---

# DEPLOYMENT STAGE: engine v4 (2026-12-04)
Details: `docs/DEPLOYMENT_V4.md`.

- The streaming, causal `HREngine` gives the same results as the research version (94% of seconds within ±1 BPM).
- About 1.4 M MAC/s and ~35 kB RAM, so it fits an ESP32 and an STM32F4.
- In "reliable only" mode (new person, no Polar) the MAE is: sitting 1.7, standing 2.1, walking 1.9 BPM, at 93%, 94% and 64% coverage.
- Cold start (the person puts on the vest during the activity): first reliable value after 14 s at rest and 27 s while walking. Wrong "locks" rarely get the `reliable` flag (8.6% of seconds with an error > 10 BPM).

Iterations 4 and 5 (benchmark of ~50 methods → v5 and **v6**, then parameter optimisation) are described in `docs/ALGORITHM_CATALOG.md`, sections J–L, and summarised in `docs/BEST_ALGORITHMS.md`.

---

# NEW HARDWARE: recordings R11–R16 (2026-12-04, session S09)
Changes: ±4 g, `device` moved between chest-1 and chest-2 on the body, back sensor working (0% dropouts). Files: R11 newDiffMovStabilization, R12 newDiffMovWithoutStab, R13 newWalkHighBpmFastWalkEndStab, R14 newSittingStab, R15 newStandingStab, R16 newLastMovFasterStab.
The `label` column is `none`, so the activity in mixed files was derived from the chest motion level (`data/metadata/activity_intervals.csv`; pauses marked `standing`, the ends of R13 (> 260 s) and R16 (> 45 s) marked `walk_fast` from the file names). Used only for evaluation.
**Nothing was tuned** on these files: it is an independent test of the frozen methods.

- ±4 g range confirmed: values up to 28 (chest-1) and 39.2 m/s² (back, 1 sample at the range limit).
- E40 (`experiments/runners/new12_eval.py`), MAE [BPM]: v6 **2.07** (sitting 1.20 | standing 2.71 | walking 2.19 | walk_fast 1.56); v4 2.07, v5 2.10, B03 2.07, H2 2.07: on the new hardware all methods are practically equal. The old algorithm (legacy) 10.09.
  v6 reliable mode: 1.6 BPM at 93% of the time (walking 86%, walk_fast 98%). v6 within ±5 BPM: walking 89%, walk_fast 95%.
- E41: without the 110 BPM prior the result is identical (2.07), so the prior does nothing here; 150 s cold start: 1.8–2.1 BPM from the first 30 s.
- E42 (`new12_difficulty.py`): at the same difficulty (distance of HR from a cadence harmonic, motion level) the new hardware has a 2–5× smaller error (e.g. distance 10–20%: 2.0 vs 5.3; motion 1.5–2.5 m/s²: 1.7 vs 9.9), although the motion in the new files was even stronger (median 1.42 vs 1.14). The improvement comes from the hardware, not from easier recordings.
- Back sensor: back cadence = chest cadence in 94% of windows, motion-level correlation 0.998, so the back gives no new step information. Motion from the back only makes R12 worse (4.71 vs 3.12); the back as a cardiac channel makes things worse (2.20). E43: the back explains ~0–15% of the chest 20–60 Hz signal (the other chest sensor 35–89%), so it is useless as a noise reference for subtraction.
- Limitations: one day, probably one person, HR ≤ 138, no marching and no very fast walking (motion > 2.5 m/s²).

## E44: re-tuning v6 with the new data (`tune_search3.py`, `tune3_single.py`)
- ~430 configurations (300 random + 2× coordinate descent); objective: mean MAE over activities on R11–R16 with a regression guard on the old DEV.
- Best configuration on all new files: 1.69 vs v6 1.92, but the **honest test (nested leave-one-new-file-out)** gives tuned 2.47 vs default 2.07 BPM, difference +0.40 [−0.31; +1.24]: the tuning overfits (R12: 6.41 vs 3.13).
- Single changes from v6: the best give −0.1 BPM (beta 0.7; cad_pen 0.5; sr 1.0), but each makes some files, the old DEV or TEST worse.
- Decision: **v6 parameters unchanged** (the second time with the same outcome: v6 is on a plateau; the remaining ~2 BPM error is close to the accuracy of the Polar reference).

## E45: live version of v6 (`../live/heartsense_live/engine.py`)
- Streaming, causal v6 (H3), self-contained (numpy + scipy); `../live/live_hr.py`: serial port / replay + window.
- Agreement with batch v6 (`experiments/runners/verify_live_v6.py`, 10 recordings, 5823 s): MAE vs Polar 1.99 (batch 2.01); ±1 BPM in 99–100% of seconds (R09 94%). ~45× faster than real time. Handles lost lines (2 ms grid) and the t_us wrap.

## LIVE TEST: session R17 (2026-12-07)
- 15.5 min on the ±4 g firmware with the device slot renamed chest-3 and the CS pins chest-2 = GPIO5, chest-3 = GPIO4; Polar over BLE recorded live; HR 75–149; sitting, standing, walking and fast walking, unlabelled.
- Live app output (replayed with the same engine): **MAE 4.0 BPM all seconds; reliable 70% of the time with MAE 2.3 BPM; 79% of seconds within ±5 BPM.**
- Per detected activity: sitting 2.5, standing 3.9, walking 4.1, fast walking 4.2 BPM.
- Most of the error is in the first ~6 minutes (repeated stop/start, HR jumping 80 ↔ 115 within seconds); the rest of the session, including the rise to 149 BPM during fast walking, is tracked within a few BPM.
