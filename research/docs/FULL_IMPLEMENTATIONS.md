# Full implementations of the literature methods (iteration 6)

Why this exists: the iteration-4 benchmark (catalogue section J) tested several literature methods in a shortened form,
for example "TROIKA" was SSA only and "Harmonic MUSIC" had 2 fixed harmonics. A negative result for such a version says
nothing about the published method. Every method found in the research documents (`LITERATURE_REVIEW.md`,
`METHODS_FROM_OTHER_FIELDS.md`, `ALGORITHM_CATALOG.md`) was therefore re-implemented as close to its source as
possible, one file per method in `src/full/`, and evaluated against v6. **v6 was not modified.**

- Harness: `src/full/common.py`. It provides raw 500 Hz signals, the 50 Hz cache, the same window grid as v6 and the
  same motion features.
- Runner: `experiments/runners/full_run.py`.
- Report: `experiments/runners/full_report.py`. It writes `results/tables/full/summary.csv`.
- Unit checks on synthetic signals: `python -m unittest tests.test_full_units`.

Every method is evaluated in two modes:
- **native**: the complete published pipeline, including its own tracker, and its own read-out where the paper has one.
- **tail**: the method's evidence map, fed to the same decision tail (HMM, cadence penalty, prior) that v6 uses.
  This separates the value of the representation from the value of the tracker.

## Coverage and fidelity audit

Fidelity levels:
- **F**: full. Every step of the source is implemented. Unspecified details are filled with stated choices.
- **F\***: full algorithm, but one documented part cannot be transferred, or was not stated in the source.
- **R**: reconstructed. The source text was not readable, so the method was built from secondary descriptions.
- **A**: project adaptation. The method is inspired by the source, not its recipe.

"Source read" says how much of the source text was actually read while implementing.

### PPG and motion-artefact family

| File | Method | Source read | Fidelity | Deviations / unknowns |
|---|---|---|---|---|
| f05 | TROIKA (Zhang 2015) | arXiv HTML; verification stage only as a summary | F\* | SSA grouping: the paper's clustering is not specified, so components are grouped by dominant frequency. Bin parameters converted to BPM. Initialisation uses the first window (no "keep still" phase). F05b: no temporal difference. |
| f06 | JOSS (Zhang 2015) | arXiv HTML | F\* | The paper's "Smoother" (ref. 20) is not described, so polynomial trend fits are used. The number of windows before "discovery" is not stated (3 used). |
| f07 | WFPV online + offline Viterbi (Temko 2017) | author's MATLAB code | F | Spectrum cropped to 40–200 BPM instead of 60–180. The Viterbi transition matrix is counted from the reference HR of the other recordings, as in the code (leave-one-recording-out). This uses labels, so it is not a product candidate. |
| f08 | SpaMA (Salehizadeh 2016) | MDPI full text (methods) | F\* | The PPG/accelerometer matching tolerance is not stated (±7.5 BPM used). Stage 5 (sinusoidal PPG reconstruction) does not affect HR and is omitted. |
| f19 | RLS (Yu & Liu 2020) | MDPI full text | F\* | Filter order and P(0) are not stated (16, 100). A symmetrisation/reset safeguard was added against P wind-up. The absolute AO thresholds (in g) never fire on our signal, which is ~10× smaller, so F19c uses relative thresholds. |
| f19b | multi-reference RLS | — | A | x/y + back as references |
| f25 | RLS + harmonic MUSIC ("DR-MUSIC" idea) | radar paper not read | A | |
| f28 | multi-reference NLMS (Widrow 1975) | textbook | F | |

### SCG / BCG family

| File | Method | Source read | Fidelity | Deviations / unknowns |
|---|---|---|---|---|
| f09 | CLIE + multichannel Bayesian fusion (Brüser 2013/2015) | from memory | R/F\* | Estimator definitions are standard. Run on the 0.5–10 Hz filtered envelope. |
| f11 | MODWT, sub-bands 1–3 (Skoric 2024) | Europe PMC: first third verbatim, rest summary | F\* | Wavelet and depth not stated (sym4, 6). The authors' HR algorithm (ADA) is not described, so project read-outs are used. F11b: soft thresholding (A). |
| f27 | Skoric 2024 TF mask + NMF with the lateral axis | summary only | R | CWT wavelet and scales, NMF solver and component order are assumed. |
| f27b | NMF with cadence-based component assignment | — | A | |
| f18 | Cepstrum + sensor fusion (Zhu 2014) | full text (PDF) | F\* | Fusion is the maximum per lag bin, as in the paper. **The paper has no dynamic channel selection; it is listed as future work. The earlier "CPP selection" version was wrong and was replaced.** Smoothing cut-offs not stated. The weight gate (8.5) is an absolute value and is not used. F18b: the paper's lag range. F18c: the same method on the envelope (A). |
| f21 | Template matching (Centracchio 2023) | MDPI full text | F\* | The template is chosen manually in the paper; here the medoid beat of the first 30 s. MinPeakDistance 500 ms caps HR at 120 BPM. F21b (0.33 s) and F21c (+ template update) are adaptations. |
| f22 | DTW quality index (Zia 2020) | not accessible | R | Template = median beat of the window. DTW band 10%. |
| f26 | Cross-person template bank (arXiv 2408.09513) | not read | R | Uses the project's per-recording templates, excluding the same person. |

### Methods from other fields

| File | Method | Source read | Fidelity | Deviations / unknowns |
|---|---|---|---|---|
| f01 | Autogram (Moshrefzadeh & Fasana 2018) | not accessible | R | Wavelet (db6), depth 5, and the exact kurtosis definitions are from secondary descriptions. Squared envelope averaged to 50 Hz. |
| f02 | Fast kurtogram (Antoni 2007) | from memory | F\* | Same 1/3-binary partition. The bands use FFT-domain analytic filters instead of the decimated filter tree. |
| f03 | Harmonic NLS + MAP order (Christensen & Jakobsson) | textbook | F | Exact least squares (no white-noise approximation). Multichannel. |
| f04 | Harmonic MUSIC + order estimation (Christensen 2007; Hsieh 2024) | arXiv HTML (Hsieh) | F | No forward–backward averaging (not in the source). Subvector length M = 100. |
| f12 | VMD (Dragomiretskiy & Zosso 2014), EMD (Huang 1998) | algorithm papers | F | Applied to the cardiac envelope (10 s, every 2 s). |
| f29 | CEEMDAN (Torres 2011) | algorithm paper | F | I = 50 noise realisations, ε0 = 0.2. |
| f13 | Cadence-tracking comb (harmonic regression) | textbook | F | |
| f14 | Particle filter (Arulampalam 2002; idea of Nathan & Jafari 2018) | Nathan & Jafari not accessible | F\* | The tracker runs on the v6 evidence, so this tests the tracker only. |
| f15 | Cyclic coherence / EES via the cyclic modulation spectrum (Antoni) | from memory | F\* | CMS estimator. The refined Fast-SC of Antoni 2017 is not implemented: it is a faster and finer computation of the same quantity. |
| f16 | YIN, all 6 steps | paper | F | |
| f17 | SWIPE′ (Camacho & Harris 2008) | from memory | F\* | Linear frequency scale instead of ERB. |
| f20 | Subharmonic summation (Hermes 1988) | from memory | F\* | No auditory weighting. |
| f23 | Time-synchronous averaging residual (McFadden 1987) | textbook | F | |
| f24 | STA/LTA (Allen 1978) | textbook | F | Thresholds 2.5 / 1.5. |
| f30 | FastICA (Hyvärinen & Oja 2000) | textbook | F | Blind selection of the most periodic component. |

### Not implemented, and why

- **CNN / BeliefPPG / Lee & Whang 2018:** neural networks are excluded from the product by decision.
- **CITRUS (arXiv 2607.18818):** the source is unverified, and it is the same paradigm as v6 (candidates + tracker).
- **CCA:** periodicity-maximising linear combinations are covered by πCA (A08, already a full implementation).
- **GBM candidate ranking (#49):** already tested in full (E06); it needs labels.
- **Methods that were already complete in iteration 4** and are short because the method is short, not truncated:
  - A01–A04 envelopes;
  - A07 PCA;
  - A08 πCA;
  - A14–A16;
  - B03, B07, B08 quality switching.

## Results (2026-12-09)

Setup:
- 44 variants on all 21 segments of R01–R17 (11 127 s).
- Error = |HR − Polar(t − 3 s)|.
- "vs v6" = MAE difference with a 95% block-bootstrap CI (60 s blocks, 2000 resamples). Negative means better than v6.
- Groups: OLD = R01–R10 (old hardware), NEW = R11–R16, LIVE = R17.
- Full table: `results/tables/full/summary.csv` (also per activity and per TEST recording), printout in
  `results/tables/full/report.txt`, per-second estimates in `results/tables/full/frames/`, runtime in `runtime.csv`.

### Best variants

| Variant | Mode | score2 DEV | OLD MAE (vs v6) | NEW MAE (vs v6) | LIVE MAE (vs v6) | ms per s |
|---|---|---|---|---|---|---|
| **v6 (H3), reference** | tail | 11.94 | 5.19 | 2.07 | 4.06 | 6.6 |
| F22 DTW-SQI fusion (Zia) | tail | 14.24 | 6.54 (+1.35 [+0.70; +2.15]) | 2.03 (−0.04 [−0.34; +0.16]) | 5.03 (+0.97 [+0.19; +2.15]) | 8.0 |
| F30 FastICA | tail | 12.83 | 6.67 (+1.48) | 2.22 (+0.15, n.s.) | 6.41 (+2.35) | 19 |
| F14 particle filter on the v6 evidence | native | 12.66 | 5.86 (+0.67 [+0.26; +1.11]) | 2.23 (+0.15, n.s.) | 4.22 (+0.16, n.s.) | 5.3 |
| F11 MODWT sub-bands 1–3 (Skoric) | tail | 13.12 | 6.86 (+1.66) | 2.38 (+0.30, n.s.) | 7.20 (+3.14) | 1.7 |
| F18c cepstrum fusion on the envelope (Zhu, adapted) | tail | **11.09** | 7.62 (+2.43) | 2.39 (+0.32, n.s.) | 4.97 (+0.91) | 1.4 |
| F19 RLS (Yu & Liu) | tail | 13.45 | 7.72 (+2.53) | 2.56 (+0.49) | 16.08 (+12.0) | 43 |
| F07b WFPV offline Viterbi (uses labels) | native | 22.48 | 8.73 (+3.54) | 3.66 (+1.59) | 4.57 (+0.51, n.s.) | 0.5 |

Every other variant is significantly worse than v6 in all three groups. Complete ranking: `report.txt`.

### Conclusions

1. **No fully implemented literature method beats v6.** No method is significantly better than v6 in any hardware
   group. The closest:
   - **F22 DTW-SQI** ties v6 on the new hardware (−0.04 BPM, CI includes 0), but is worse on old hardware and on live.
   - **F14 particle filter** with the same evidence as v6 ties v6 on new hardware and on live, but is worse on old
     hardware. The grid HMM of v6 is at least as good, and cheaper.
2. **The published pipelines in their own form (native) fail on the vest signal.** The PPG trackers (TROIKA 45–89 BPM,
   JOSS, WFPV, SpaMA) and the beat detectors (template matching, STA/LTA, RLS AO detection, CLIE) reach new-hardware
   MAE between 9 and 89 BPM.
   - The causes are visible in the data: octave/harmonic errors of argmax read-outs, trackers locking on the step
     cadence, and absolute thresholds that do not transfer.
   - Example of thresholds: the Yu & Liu AO thresholds never fire because the chest signal is ~10× smaller, so 0%
     coverage.
   - Example of a hard-coded limit: Centracchio's 500 ms refractory period caps HR at 120 BPM.
3. **Fed to the v6 tail, almost every representation improves a lot**, often by 5–80 BPM. So most of the gap is the
   tracker, not the representation. But no representation is better than the envelope ACF of v6 overall.
4. **Complementary behaviour worth one follow-up experiment:** F18c (cepstrum fused over the chest sensors by maximum,
   on the envelope) has the best DEV score2 of all variants (11.09 vs 11.94). The reason is fast walking:
   - fast walking: 13.8 vs 17.1 BPM;
   - marching: 11.1 vs 10.4 BPM;
   - but at rest it is clearly worse: sitting 5.7 vs 1.7.

   A motion-gated combination of v6 and cepstral evidence (cepstrum only while moving fast) is the only lead from this
   iteration. It has not been tested yet.
5. **Shortened versions vs full versions.**
   - Full versions remove some iteration-4 "T−" results, e.g. MUSIC tail with order selection is 7.7 on new hardware.
   - They confirm others. TROIKA in full is worse than the SSA-only version: the second-order difference amplifies the
     2nd–3rd harmonic of the impulsive SCG pulse train, and F05b without it is better but still poor.
   - Decomposition methods (EMD, CEEMDAN, VMD, NMF, TF masking) do not reveal the heart under gait on this vest. This
     agrees with F3 (no cardiac signal in any band during heavy movement).
6. **Cost.** TROIKA (~290 ms per signal second), CEEMDAN (~420 ms), Skoric TF+NMF (~130 ms) and the autogram (~45 ms)
   are far above v6 (~7 ms) and would not run on the ESP32.

### Follow-up: motion-gated fusion of v6 and cepstral evidence (F31)

Runner: `experiments/runners/fusion_v6_cepstrum.py`. Tables: `results/tables/full/fusion_grid_dev.csv`,
`fusion_eval.csv`.

Rule: F = F_v6 at rest; F = (1 − a)·F_v6 + a·C_cep when the motion intensity exceeds m_thr. The result goes into the
unchanged v6 tail.

Tuning (DEV only):
- grid m_thr ∈ {0.3 … 3.0}, a ∈ {0.25 … 1};
- chosen m_thr = 0.6, a = 0.75 (median motion intensity: walking 0.8, marching and fast walking 1.8);
- DEV score2 11.94 → 9.86: fast walking 17.1 → 13.8, marching 10.4 → 9.3, rest unchanged.
- This DEV number is optimistic because the parameters were tuned on it.

Held-out evaluation (MAE in BPM, difference vs v6 with 95% CI):

| Group | v6 | Fused | Difference | Notes |
|---|---|---|---|---|
| TEST (R05, R10; old hardware) | 3.03 | 2.86 | −0.18 [−0.62; +0.21] | walking 2.53 → 2.81 |
| NEW (R11–R16) | 2.07 | 1.93 | −0.14 [−0.45; +0.08] | standing 2.71 → 2.15, walking 2.19 → 2.19, fast walking 1.56 → 1.73 |
| LIVE (R17) | 4.06 | 4.20 | +0.14 [−0.28; +0.58] | |

**Conclusion:**
- The gain is large on the DEV recordings, which contain marching and fast walking on the old hardware.
- On held-out data the gain is not significant: two groups lean better, one leans worse, all CIs include 0.
- On the new hardware, fast walking is slightly worse (1.56 → 1.73).
- The held-out data contain almost no marching or fast walking on the old hardware, where the method helps. So the
  hypothesis "the cepstrum helps under heavy gait" is not confirmed or refuted on independent data.

**Status: T0, candidate.** Not adopted into the live engine. It needs new recordings with marching and fast walking on
the new hardware before it can replace v6.

## Coverage check: is every method found in the research compared with v6 on all data?

All rows below are on the same 21 segments of R01–R17, with the same metrics and bootstrap as the tables above.
Source of the figures: `results/tables/full/summary.csv`.

| Group | Where | Variants | Compared with v6 on R01–R17 |
|---|---|---|---|
| Literature methods, full implementations | `src/full/f01`–`f30` | 44 (+ F31 fusion) | yes |
| Iteration-4/5 benchmark methods (A00–A29, B01–B08, v5), run unchanged | `src/full/f40_iter4_bridge.py` | 39 | yes (until now only R01–R10) |
| Project ideas H5, H17, H18, H19 (step template, gait-phase normalisation, masked ACF, cross-sensor cancellation) | `src/full/f41_project_methods.py` | 4 | yes (until now only R01–R10) |

Sanity check of the bridge: A00 (v4) reproduces its iteration-4 DEV score2 (13.35 vs 13.36 in the catalogue).

### Results for the iteration-4/5 methods and the project ideas

- **Nothing is significantly better than v6** on OLD, NEW or LIVE.
- The only significant "better" is F31 on OLD, but its parameters were tuned on the DEV part of OLD. On held-out data
  it is not significant (see above).
- **Ties with v6 on the new hardware, but worse on old hardware or live:**
  - B03 variants (k = 2/3, with filterbank);
  - envelope types A01–A04;
  - hybrids A22, A26 and A29;
  - cross-sensor correlation A16;
  - H5 step-template subtraction.

  On NEW, MAE is 1.99–2.07 BPM and every CI includes 0. The new on-body hardware is easy for every envelope + ACF
  method, so it does not separate them. The old hardware and the live recording do.
- **Closest overall: B03 (plain SQI switching, the core of v6).**
  - OLD: +0.04 [−0.02; +0.09]
  - NEW: 0.00
  - LIVE: +0.31 [+0.04; +0.71]

  The rest-time filterbank pool that v6 adds on top of it is what helps on the live recording.
- **v4** (A00, what v6 replaced) is worse than v6 on OLD (+1.35) and on LIVE (+2.75).
- **v5** is worse than v6 on OLD (+0.51) and on LIVE (+1.71).

### Not compared on R01–R17, with the reason

- **Neural networks (A18–A21, catalogue K):** excluded from the product by decision.
- **H12 GBM candidate ranking and H20 physiological prior:** both are trained on Polar labels. They were evaluated
  leave-one-session-out earlier (E06, E10).
- **H22 self-learned beat template (#68):** replaced by the generic-template matched filter (#69), which is part of v6.
- **B06 median vote:** an ensemble of trackers that are already in the table.
- **Parameter and design ablations of catalogue sections A–I:** bands, axes, tracker σ, priors, gates and penalties.
  They are not separate algorithms but choices inside the v4/v6 pipeline. Each was decided in its E-experiment on
  R01–R10, and v6 is the combination of the winners.
- **The legacy live_scg_3 app (`results/baseline/`):** the starting point, not a method from the research. It was
  evaluated on R01–R10 only.

## Back sensor revisited (iteration 6b)

**Question.** With more data now available, can the back sensor make v6 more accurate, or at least make its
`reliable` flag more trustworthy?

**Code.** `src/full/f42_back_sensor.py` (variants) and `experiments/runners/back_sensor_study.py` (visibility and
reliability).

**Tables.** `results/tables/full/back_visibility.csv`, `back_reliability.csv`, `summary.csv`.

**Data.** The back sensor works in R01–R07 (R04 and R06 have about 15% dropouts) and in all of R11–R17. It is missing
in R08 (89%), R09 and R10 (100%). Every variant falls back to plain v6 where the back is missing.

### What the back sees

A window counts as a hit when the off-cadence ACF peak of one channel is within ±5 BPM of the Polar.

| Group | State | Chest z, 3 sensors | Back z | Back x | Back y | Best back channel |
|---|---|---|---|---|---|---|
| OLD (R01–R07) | rest | 65–73% | 26% | 19% | 20% | 42% |
| OLD (R01–R07) | moving | 19% | 8% | 9% | 9% | 9% |
| NEW (R11–R16) | rest | 80–84% | 40% | 45% | 30% | 68% |
| NEW (R11–R16) | moving | 72–83% | 21% | 21% | 20% | 20% |
| LIVE (R17) | moving | 41–66% | 15% | 20% | 16% | 18% |

The heartbeat is 2–4× less visible on the back than on the chest. While moving, the back is close to chance.

### Five ways of using the back, each a minimal change of v6

MAE differences are against v6 in BPM, with 95% block-bootstrap confidence intervals.

| Variant | DEV score2 | OLD | NEW | LIVE |
|---|---|---|---|---|
| v6 | 11.94 | 5.19 | 2.07 | 4.06 |
| K1a: back z as an extra cardiac channel | 12.04 | +1.23 [+0.48; +2.06] | +0.13 [+0.04; +0.24] | +0.26 [−0.10; +0.80] |
| K1b: all back channels | 12.41 | +1.27 [+0.63; +2.03] | +0.22 [+0.08; +0.38] | +0.79 [+0.13; +1.56] |
| K2: extra penalty at the back cadence | 11.33 | +0.12 [−0.10; +0.43] | +0.36 [−0.03; +1.13] | +0.65 [+0.18; +1.23] |
| K3: penalise what is periodic on the back, λ = 0.25 | 11.87 | −0.03 [−0.20; +0.15] | +0.12 [−0.02; +0.31] | +0.24 [+0.06; +0.46] |
| K3: λ = 0.5 | 11.91 | −0.18 [−0.46; +0.10] | +0.17 [−0.02; +0.37] | +0.54 [+0.08; +1.18] |
| K3: λ = 1.0 | 10.69 | −0.22 [−0.47; +0.03] | **+2.20 [+0.37; +4.60]** | **+2.59 [+0.45; +5.38]** |
| K4: envelope-domain cancellation by the back | 16.30 | +1.09 [+0.04; +2.24] | +0.62 [−0.20; +1.86] | +1.32 [+0.14; +2.72] |

### Back as a confirmation of the v6 estimate

The back "agrees" when its best channel peaks within ±5 BPM of v6. The figures below are the share of seconds marked
reliable and the MAE on those seconds.

| Rule | NEW | LIVE |
|---|---|---|
| v6 | 93%, 1.63 BPM | 71%, 2.38 BPM |
| v6 and the back agrees while moving | 54%, 1.85 BPM | 27%, 3.44 BPM |
| v6, or the back agrees with conf ≥ 0.2 | 95%, 1.77 BPM | 79%, 2.89 BPM |

The stricter rule removes most of the reliable time and does not lower the error. The looser rule adds time but with a
larger error. Neither is better than the v6 flag.

### Conclusion

The back sensor does not help v6 on any of the data, in any of the six ways tested.

- **Why.** The heartbeat is weak on the back. While moving, the back adds about as much noise as information. Its step
  rhythm duplicates the chest (cadence identical in 94% of windows, E43).
- **K3 at λ = 1.** This is the only variant that improves the old hardware and DEV (marching and fast walking).
  It makes the new hardware and the live session significantly worse, so it is not adopted.
- **Supersedes E43.** This confirms and extends E43, which was tested on R11–R16 only. The 3-sensor configuration stays.

## How many chest sensors are needed? (iteration 6c)

**Code.** `experiments/runners/sensor_subsets.py`.

**Tables.** `results/tables/full/sensor_subsets_hr.csv`, `sensor_subsets_activity.csv`, `summary.csv` (rows `S_chest*`).

**Method.** v6 is rebuilt for every subset of {chest-1, chest-2, chest-3 (device)}. In each rebuild:
- the channel pools, the matched filter and the motion/cadence use only the sensors of the subset;
- nothing else is changed.

The full subset reproduces v6 exactly (maximum difference 0.0 BPM). Activity and steps come from the live engine with
the dropped sensors sent as 0.000, which the firmware uses for "missing".

### Heart rate

MAE in BPM. The difference vs v6 has a 95% block-bootstrap confidence interval. "Reliable" is the share of time marked
reliable.

| Sensors | OLD | NEW | LIVE (R17) | Reliable NEW / LIVE |
|---|---|---|---|---|
| **1+2+3 (v6)** | 5.19 | 2.07 | 4.06 | 93% / 71% |
| **1+3** | 5.26, +0.07 [0.00; +0.16] | 2.08, +0.01 [−0.03; +0.05] | 4.20, +0.14 [−0.04; +0.41] | 93% / 68% |
| 1+2 | 5.19, 0.00 [−0.08; +0.07] | 2.10, +0.03 [−0.01; +0.08] | 4.41, +0.35 [+0.01; +0.75] | 92% / 64% |
| 2+3 | 6.62, +1.43 [+0.58; +2.53] | 2.05, −0.02 [−0.09; +0.04] | 4.69, +0.63 [−0.42; +2.40] | 94% / 73% |
| 1 | 5.36, +0.17 [−0.07; +0.41] | 2.30, +0.23 [+0.07; +0.44] | 5.32, +1.26 [+0.55; +2.06] | 87% / 48% |
| 2 | 6.79, +1.60 [+0.66; +2.76] | 2.19, +0.12 [−0.07; +0.41] | 4.82, +0.76 [−0.19; +2.46] | 93% / 63% |
| 3 | 6.92, +1.73 [+0.83; +2.86] | 2.08, +0.01 [−0.14; +0.14] | 4.62, +0.56 [−0.16; +1.62] | 92% / 67% |

### Activity and steps

Activity accuracy against the evaluation labels:
- 72% for 3 sensors and 72% for every pair;
- 69–72% for a single sensor (chest-1 alone: standing 67% vs 87%).

Steps per minute are the same for every subset: the median difference from the 3-sensor value is 0, and 99–100% of
seconds are within ±5 steps/min.

### Compute and memory (on the device)

| Sensors | Channels while moving | Channels at rest | Share of the 3-sensor work and envelope memory |
|---|---|---|---|
| 3 | 7 | 31 | 100% |
| 2 | 5 | 21 | ≈ 2/3 |
| 1 | 3 | 11 | ≈ 1/3 |

v6 with 3 sensors already needs only ~10% of one ESP32 core, so compute is not the constraint.

### Conclusion

- **Two sensors are enough, provided it is the right pair.** chest-1 + chest-3 is within 0.15 BPM of v6 everywhere,
  and none of the differences is significant.
- **The pair matters:**
  - chest-2 + chest-3 is as good on the new hardware, but loses 1.4 BPM on the old hardware and has a wide interval on
    the live session;
  - chest-1 + chest-2 loses 0.35 BPM on the live session, which is significant.
- **One sensor is not recommended.** It loses up to 1.3 BPM on the live session, and its reliable time falls to 48–67%.
- **Limitation.** The new-hardware evidence comes from one day and probably one person (R11–R17). Sensor positions
  should be documented before the hardware is changed (open question 7).

## Iteration 7: transitions and reliability

**Code.**
- `src/full/tracker_tr.py`: v6 tail with transition mechanisms;
- `src/bench/v61.py`: the adopted version;
- `experiments/runners/transitions_tune.py`, `transitions_window.py`, `transitions_final.py`, `reliability_rule.py`,
  `verify_live_v61.py`.

**Protocol.** Every choice was made on DEV (R01–R04, R06–R09) and NEW (R11–R16). TEST (R05, R10) and the live session
R17, where the problem was seen, were held out.

**Diagnosis (R17).**
- The error concentrates where the Polar changes fast. The estimate is 3.7–15 BPM too low while the heart rate rises
  and 5.7 BPM too high while it falls.
- Relative to the Polar, the estimate trails by about 5 s during transitions, against about 3 s elsewhere.

### What was tried for the transitions

| Mechanism | Result |
|---|---|
| Wider tracker transitions (σ) after a motion change-point, or when the evidence disagrees with the tracker (IMM-like) | fast-change MAE on the selection set 5.52 → 5.36 at best; R17 unchanged |
| Larger σ everywhere | worse on NEW |
| Trend compensation (estimate + k × slope) | worse everywhere (the slope is too noisy) |
| A fixed shorter window (8 s or 6 s) | worse on DEV and NEW |
| **8 s window for 10 s after a motion change-point (T2 = v6.1)** | see below |

Held-out comparison of T2 with v6 (difference in BPM, 95% block bootstrap):

| Group | All seconds | Fast-change seconds |
|---|---|---|
| DEV | −0.06 [−0.10; −0.02] | −0.11 [−0.18; −0.05] |
| NEW | +0.03 [−0.03; +0.09] | +0.03 [−0.21; +0.31] |
| TEST | +0.04 [0.00; +0.10] | +0.04 [−0.10; +0.22] |
| LIVE R17 | **−0.22 [−0.49; −0.02]** | **−0.27 [−0.47; −0.11]** |

**Adopted as v6.1.** It is a modest gain: most of the transition error comes from noisy evidence during stop/start, not
from tracker lag.

### Reliability

Under the v6 rule 30% of R17 is not reliable, and **about half of those seconds really are more than 5 BPM off**. The
candidate rules were compared at the same share of good seconds among reliable ones on the selection set:

| Rule | Reliable time, TEST | Reliable time, R17 | Notes |
|---|---|---|---|
| v6 rule | 64% | 70.5% | |
| v6 or a stable estimate (\|Δhr\| over 5 s ≤ 2, conf ≥ 0.2, raw argmax agrees) | 68% | 71.9% | precision unchanged |
| Logistic regression on 10 features (leave-one-recording-out) | 65% | 72.4% | R17 precision 0.915 vs 0.922 |

Two other ideas were also tried:
- **Hysteresis:** it trades precision for time along the same frontier.
- **A third "approximate" level:** its seconds are only about 50% within ±5 BPM, so it is not useful.

**Conclusion.** The reliable flag is kept. It is already at the limit of what the features separate. More reliable
time needs a better signal (mounting, placement), not a different rule.
