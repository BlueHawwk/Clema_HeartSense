# Research plan

Status: plan written before implementation (after the audit). The literature had not been searched yet; the method names below are directions to verify, not citations. The bibliography with DOIs is in `LITERATURE_REVIEW.md`.

## 1. What the audit established (facts that shape the plan)

1. **Data:** 2 h 15 min, 10 recordings, 8 sessions, continuous Polar reference at 1 Hz, HR 71–167 BPM. Walking and marching have 4 sessions each. Sitting and standing have 1 session each.
2. **The previous algorithm** worked in a narrow range (85–100 BPM, sitting). On high-HR data it fails: R05 MAE 35–55 BPM, R04 MAE 12–17 BPM. Structural causes: 150 BPM limit, octave errors, cadence penalty when HR ≈ cadence.
3. **Channels are unreliable** (back), so the fusion must work with a varying number of sensors.
4. **Largest methodological risk:** (probably) one person and one sitting/standing session. Overfitting is easy.

## 2. Evaluation protocol (fixed before the experiments)

- **Split unit = session** (S01–S08; R07–R09 are one session S07). Main validation: **leave-one-session-out**, tuning only in inner folds (nested).
- **Untouched test set:** freeze **R10 (walking, S08)** and **R05 (high HR, S05)** for the final report. Sitting and standing have no second session. For them: (a) a temporal split of R07 and R08 into a dev block (first 50%) and a test block (second 50%) with a 30 s buffer, with the limitation clearly stated, and (b) **a request for new recordings** as a real test.
- **Reference:** Polar projected onto a 1 s grid. **Polar lag** estimated once on the dev folds (cross-correlation with the estimator) and frozen. Windows without Polar and windows crossing holes are excluded and reported.
- **Metrics** (per activity and per recording): MAE, RMSE, bias, Pearson and Spearman, Bland–Altman (LoA), % |e| ≤ 5 and ≤ 10 BPM, % octave errors (|HR/ref − 0.5| or |HR/ref − 2| < 0.08), **coverage** (share of seconds with a non-abstained output), error–coverage curves. Ranking: worst activity and MAE at coverage ≥ 80%, not just the mean.
- **Activity labels** are only used for reporting. The estimator **never gets the label**; motion recognition must come from the signal.

## 3. Phases

| Phase | Goal | Deliverables |
|---|---|---|
| **F1 Data foundation** | common loader (6 schemas → one object), missing-data mask (zeros → NaN, no hold), segments, windows, evaluator, experiment registry (CSV/JSON + commit) | `src/data`, `src/evaluation`, loader unit tests |
| **F2 Baseline** | replay of `live_scg_3` (syntax fix) + variants from section 6 of OLD_PIPELINE_ANALYSIS; check of the README numbers | `results/baseline/*` |
| **F3 Signal exploration** | where the heart is: envelope spectrograms, "heart visibility index" = envelope spectral power at f_Polar (and 2·f_Polar) vs background, per sensor, axis, band and activity; cadence–HR overlap (% windows with \|HR − k·cadence\| < 5); Polar lag | map of useful channels and bands; justification of further hypotheses |
| **F4 Research** | literature review (BCG/SCG, PPG motion artefacts, radar vital signs, machine diagnostics, pitch estimation, tracking); catalogue of ≥ 50 methods in categories 1–4 | `docs/*.md` |
| **F5 Baseline experiments** | the method families of section 4 on the same protocol | rankings per activity |
| **F6 Autonomous loop** | worst-case analysis → hypothesis → variant → test (spec, section 11) | history in `experiments/history` |
| **F7 Adaptive system** | SQI + signal-based motion detection + method selection or fusion + abstention. Comparison: universal / per-activity / adaptive / DSP+ML | final report |

## 4. Hypotheses and method directions

**Extracting the cardiac component**
- H1 *Adaptive band selection:* a fixed 20–60 Hz is sub-optimal. Choosing the band per window or channel by spectral kurtosis / kurtogram (bearing diagnostics) or by envelope periodicity improves SNR, especially during movement.
- H2 *Better envelope:* Hilbert, Teager–Kaiser energy operator, squared or homomorphic envelope instead of a 60 ms RMS; squared envelope spectrum (cyclostationary analysis).
- H3 *Beat detection:* matched filter with a self-learned SCG template (from high-SQI segments, no Polar). Intervals → HR. Allows HRV and fewer octave errors.

**Separating the heart from motion (key for walking and marching)**
- H4 *Motion references in the envelope domain:* NLMS/RLS with the device, back and other chest sensor as references, plus the cadence and its harmonics (generated sinusoids), removes the step rhythm from the envelope. The old code used the references only for display.
- H5 *Step-synchronous averaging / template subtraction:* gait is quasi-periodic. Subtract an averaged step template (like MRI or stimulation artefact removal in ECG) or use a comb filter tracking the cadence.
- H6 *Multichannel separation:* PCA, ICA, CCA and **Periodic Component Analysis** (maximising periodicity in the HR range); also GEVD contrasting the "HR band" vs the "step band" across 9–12 axes.
- H7 *Spectral removal of step harmonics instead of a penalty:* model the spectrum as a family of heart harmonics plus a family of step harmonics and separate them jointly (multi-pitch estimation), following the PPG approaches (TROIKA/JOSS, spectral peak tracking). Solves the HR ≈ cadence case that the old code broke.

**Frequency estimation and tracking**
- H8 *Octave robustness:* harmonic sum / product spectrum, cepstrum, YIN/SWIPE-like methods (speech pitch estimation), which directly address T/2 vs 2T.
- H9 *Better tracker:* Viterbi (offline and with 2–5 s delay), particle filter with a harmonic model, transition model depending on motion intensity (faster HR changes under exercise), grid 40–200 BPM.
- H10 *Quality-weighted channel fusion:* weight each axis's ACF and spectrum by its SQI instead of averaging; robust to dropped sensors. Ablation of sensors and axes (chest-1, chest-2, device, back; 3 vs 4 sensors).
- H11 *Window length:* 4–16 s; trade-off between resolution and latency; quality-adaptive window.

**ML/DL (carefully: little data, probably one person)**
- H12 *Learning to rank candidates:* DSP produces 5–10 HR candidates (spectral peaks, ACF, ×½, ×2) and a small model (GBM) picks the right one from features (strength, cross-channel agreement, distance from cadence, continuity). Few parameters, interpretable.
- H13 *1D CNN / TCN* on multichannel envelopes or spectrograms, with augmentation (time resampling = HR shift, channel mixing, injecting step artefacts from other sessions) and self-supervised pre-training on unlabelled segments. Hypothesis: an advantage over DSP **only** in walking/marching. Overfitting risk assessed with LOSO.

**System**
- H14 *SQI and abstention:* better to return "no result" than to guess. The goal is to dominate the error–coverage curve, not just the MAE.
- H15 *Adaptation to the motion state from the signal* (rest / walking / marching, from the 0.5–4 Hz band) vs one universal estimator.

Methods from other fields to study in F4: kurtogram and envelope analysis (bearings), cyclostationarity, multi-pitch and harmonic sum (speech and music), breathing/heart separation in FMCW radar (removing breathing harmonics ≈ step), STA/LTA and matched filter (seismology), synchronous averaging (gearboxes).

## 5. Proposed success criteria

| Activity | MAE | Coverage | Octave errors |
|---|---|---|---|
| Sitting | ≤ 3 BPM | ≥ 90% | < 1% |
| Standing | ≤ 3 BPM | ≥ 90% | < 1% |
| Walking | ≤ 5 BPM | ≥ 80% | < 3% |
| Marching / fast | ≤ 8 BPM | ≥ 60% | < 5% |

## 6. Data needs (recommendation)

1. 2–3 more sitting and standing sessions (other days, vest put on again).
2. At least 1–2 other people (generalisation test).
3. **RR** recording from a Polar H10 (or ECG): a beat-level reference and a lag estimate.
4. Synchronisation marker: 3 taps on the vest at the start.
5. Activity labels by key press during the recording. ±4 g for marching.
6. A mixed protocol in one recording: sitting → standing → walking → sitting (transitions and HR changes).

## 7. Resources and organisation

CPU 12 threads, RAM 32 GB, RTX 2060 6 GB. DSP experiments run in parallel per session (joblib, ≤ 10 processes); DL with small GPU models. Every experiment gets an ID, a YAML/JSON config, CSV metrics and a commit hash. State is kept in `EXPERIMENT_STATE.md`. Raw data are git-ignored and protected by SHA-256 in the manifests.
