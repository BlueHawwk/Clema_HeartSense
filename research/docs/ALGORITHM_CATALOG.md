# Algorithm catalogue: methods, variants and combinations

Category: 1 = HR from mechanical signals; 2 = similar biomedical problem; 3 = another field; 4 = project hypothesis.
Status:
- **T+**: tested, helps;
- **T−**: tested, does not help or hurts;
- **T0**: tested, no effect;
- **P**: planned;
- **O**: rejected with a reason.

Experiment numbers refer to `experiments/history/registry.csv`.

## A. Extracting the cardiac component
| # | Method | Cat. | Status | Result / reason |
|---|---|---|---|---|
| 1 | Butterworth BP 20–60 Hz (legacy) | 1 | T+ | best band for the ACF (E03) |
| 2 | BP 10–30 Hz | 1 | T0 | spectrally better at rest (F3), worse during movement (E03) |
| 3 | BP 5–15 Hz | 1 | T− | dominated by steps (E02) |
| 4 | BP 30–80 Hz | 1 | T+ | together with 20–60 improves marching (E07: bands (2,3)) |
| 5 | BP 50–120 / 80–200 Hz | 1 | T− | no cardiac information (F3) |
| 6 | Multi-band fusion 5–120 | 4 | T− | wide pooling hurts (E02 bands_all) |
| 7 | RMS envelope 40–60 ms | 1 | T+ | core |
| 8 | Teager–Kaiser envelope | 3 | T0 | see A01 in section J |
| 9 | Robust cap 3×median + MAD clip | 1 | T+ | legacy, kept |
| 10 | Kurtogram / per-window band selection | 3 | T− | see A06 |
| 11 | MODWT decomposition | 1 | P | Skoric 2024 |
| 12 | EMD / CEEMDAN / VMD | 1,2 | O | MCU cost; no cardiac signal during movement in any band (F3) |

## B. Periodicity representation
| # | Method | Cat. | Status | Result |
|---|---|---|---|---|
| 13 | Envelope spectrum, argmax | 1 | T− | sitting MAE 5.5 vs ACF 2.0 (E01/E03) |
| 14 | Spectrum + harmonic sum P(f)+P(2f) | 3 | T− | E02 |
| 15 | Spectrum + subharmonic penalty | 3 | T− | E02 |
| 16 | Unbiased envelope ACF (legacy) | 1 | T+ | E03 |
| 17 | ACF + w2·ac(2T) (SHS-like) | 3 | T+ | w2 = 0.5 better than 0.25 (E04) |
| 18 | ACF − wh·ac(T/2) (YIN-like, anti-octave) | 3 | T+ | wh = 0.3 (E04, E07) |
| 19 | AMDF / YIN-CMNDF | 3 | T− | E16 |
| 20 | Envelope cepstrum | 1,3 | T− | E16 |
| 21 | Squared envelope spectrum (cyclostationarity) | 3 | T0 | ≈ #13 |

## C. Channel fusion
| # | Method | Cat. | Status | Result |
|---|---|---|---|---|
| 22 | Mean ACF over all axes (legacy) | 1 | T+ | baseline |
| 23 | z axes only (dorso-ventral) | 4 | **T+** | walking 18.6 → 12.3 MAE (E03). The largest single improvement |
| 24 | Norm of the band-passed vector | 4 | T− | E03, E04 |
| 25 | Weighting by peak salience | 1 | T0 | E03, E04 |
| 26 | Geometric mean of spectra | 2 | T− | E02 |
| 27 | chest-1 + chest-2 only | 1 | T0/T− | E02, E03; the device sensor helps |
| 28 | Without back | 4 | T0 | important: works on 3 sensors |
| 29 | πCA / GEVD (periodicity) | 3 | T+ at rest | A08, A27 |
| 30 | PCA / ICA / CCA of channels | 2 | T0 | A07 |
| 31 | Bayesian channel fusion | 1 | T− | A10, B04 |

## D. Motion removal
| # | Method | Cat. | Status | Result |
|---|---|---|---|---|
| 32 | RLS with device/back reference (legacy preview, Yu 2020) | 1 | O | the references contain the heart (F3: the device sees the heart like the chest) |
| 33 | Multi-reference NLMS | 2 | O | same |
| 34 | Spectral suppression with the motion-reference spectrum (SpaMA, JOSS) | 2 | T− | E02 alpha, E03: hurts (too wide) |
| 35 | Cadence-harmonic penalty ½, 1, 2× (legacy in another form) | 1 | **T+** | walking 7.2 → 3.7; marching 34 → 22 (E05). Tolerance 10% |
| 36 | Penalty with 1.5× harmonic | 4 | T− | E05 |
| 37 | Step template in the raw band | 3 | T0 | phase jitter destroys the template (prototype) |
| 38 | Step template on the envelope | 3 | T0 | removes the step lines, does not reveal the heart (prototype + 60 s probe) |
| 39 | Comb filter tracking the cadence | 3 | P | frequency-domain equivalent of #38 |
| 40 | Harmonic MUSIC with a step model | 3 | T− | A12 |

## E. Tracking
| # | Method | Cat. | Status | Result |
|---|---|---|---|---|
| 41 | HMM forward σ = 1, prior 80 (legacy) | 1 | T+ | baseline |
| 42 | HMM with motion-dependent σ (1.5/3) + prior 90±30 + mix 0.01 | 4 | **T+** | walking 18.6 → 12.7 (E03) |
| 43 | Fixed-lag smoothing (5 s) | 2 | T0/T− | E02, E03 |
| 44 | Offline Viterbi | 2 | T− | worse with ambiguous emissions (E03) |
| 45 | Emission exp(β·score), β ∈ {1, 2, 4, 8} | 1 | T+ | β = 1–2 best |
| 46 | Particle filter with a harmonic model | 2 | P | |
| 47 | Grid 40–200 BPM (legacy 40–150) | 4 | T+ | needed for HR up to 167 |
| 48 | Abstention by posterior mass | 2 | T+ | coverage curves (report) |

## F. Machine learning
| # | Method | Cat. | Status | Result |
|---|---|---|---|---|
| 49 | GBM candidate ranking + HMM (LOSO) | 2,4 | **T−** | sitting 7.3 under LOSO; only 58% of windows contain the right candidate (E06) |
| 50 | HR prior from motion intensity (Spearman 0.75 globally) | 4 | T+/− | needs a gate (E10); negative correlation during marching |
| 51 | 1D CNN / TCN on envelopes | 1 | T− | see section K; not used (no neural networks in the product) |
| 52 | Self-supervised pre-training | 2 | O | no neural networks in the product |
| 53 | Motion-state classifier → parameter choice | 4 | T+ (indirectly) | gating of σ and the cadence penalty by motion (motion > 0.3) |

## G. Methods found in this project (cat. 4)
- #23 selection of the dorso-ventral z axes;
- #35 in the ACF variant with 10% tolerance and a motion gate;
- #42 tracker with motion-dependent dynamics;
- the combination of YIN-like (`wh`) + SHS-like (`w2`) on the envelope ACF (#17 + #18).

## H. Iteration 2 (marching / fast walking)
| # | Method | Cat. | Status | Result |
|---|---|---|---|---|
| 54 | cyclostationary normalisation by gait phase | 3 | T− | step lines disappear, the heart stays invisible |
| 55 | "slotted" ACF with a mask of quiet phases | 3 | T− | too few pairs |
| 56 | least-squares common-mode cancellation (causal, block) | 2 | T− | E12 |
| 57 | weaker emission during movement (β_move) | 4 | T+ | stand_sit 21 → 6.5 |
| 58 | HR_ss(motion) prior in the HMM | 2,4 | T+/− | needs a gate |
| 59 | cadence-dominance gate | 4 | **T+** | fast walking 21 → 11 |
| 60 | prior self-calibration (personal offset) | 4 | **T+** | marching 12.2 → 11.2; R10 6.2 → 4.8 |

## I. Iteration 3 (new person)
| # | Method | Cat. | Status | Result |
|---|---|---|---|---|
| 61 | YIN-CMNDF on the envelope | 3 | T− | E16 |
| 62 | AMDF | 1 | T− | E16 |
| 63 | envelope cepstrum | 1,3 | T− | E16 |
| 64 | log-harmonic sum (SHS on the log spectrum) | 3 | T− | E16 |
| 65 | z-score ensemble of maps | 4 | T− | E16 |
| 66 | "last reliable HR" prior | 4 | T− | E17 |
| 67 | fixed prior + self-calibration (no learning) | 4 | T+ | E17 |
| 68 | matched filter with a self-learned SCG template | 1,3 | T+ | E18 |
| 69 | matched filter with a generic template | 1,3 | **T+** | E18/E19, in v4 |
| 70 | reliability rule (cadence dominance + confidence) | 4 | T+ | rest and walking: MAE 1.7–2.0 at 59–94% coverage |

## J. Iteration 4: benchmark (same v4 decision tail, 10 recordings)
Results: `results/tables/bench_summary.csv`, `verify_*.csv`.

| # | Method | Inspired by | Result (score2; v4 = 13.36) |
|---|---|---|---|
| A01 | Teager–Kaiser envelope | PCG/EMG | 13.25 (≈) |
| A02 | Hilbert envelope | PCG (Springer LR-HSMM) | 13.31 (≈) |
| A03 | Shannon energy envelope | PCG segmentation | 12.98 (slightly +) |
| A04 | homomorphic envelope | PCG (Springer) | 14.05 (−) |
| A05 | 8-band filterbank + autogram weights | bearing diagnostics (Autogram) | 16.42 (excellent at rest, weak in fast walking) |
| A06 | kurtogram-lite (3 best bands) | Antoni | 16.43 (−) |
| A07 | PCA first component | BSS | 13.21 (≈) |
| A08 | **πCA** (Periodic Component Analysis) | Saul & Allen; Sameni (ECG) | best in 4/5 activities, but fast walking 53 |
| A09 | X, Y, Z axes with quality weights | — | 13.57 (−) |
| A10 | Bayesian product of channels | Brüser (BCG) | 13.61 (−) |
| A11 | harmonic NLS | Christensen & Jakobsson | 29.1 (−−) |
| A12 | Harmonic MUSIC | radar vital signs | 31.6 (−−) |
| A13 | SSA with removal of gait components | TROIKA | 29.7 (−−) |
| A14 | windows of 6/10/14 s | — | 14.6 (−) |
| A15 | beat-interval histogram | BCG / spike trains | best marching 11.3, but fast walking 52 |
| A16 | cross-correlation between sensors | — | 13.40 (≈) |
| A18–A21 | 1D CNN (BeliefPPG-style) + HMM, MLP on ACF maps, hybrids | BeliefPPG, Deep PPG | see section K |
| A22–A29 | hybrids (Shannon+PCA, πCA+autogram = **A27** …) | — | A27: better than v4 in 6/7 measures |
| B01 | peak tracking with verification | TROIKA/JOSS (SP Cup 2015) | 22.9 (−) |
| B02 | Wiener filtering of the envelope spectrum with a gait reference | WFPV (SP Cup 2015) | 14.2 (walking 2.66, R05 3.42; fast walking −) |
| **B03** | **SQI switching: best channel per window** | **PhysioNet/CinC 2014** | **11.97 (+)** |
| B04 | Bayesian fusion ACF + AMDF + MAP (CLIE) | Brüser (BCG) | 17.1 (−) |
| B05 | spectral subtraction (SPECMAR) | PPG | 29.3 (−−) |
| B06 | median of 4 trackers | ensemble | 16.7 (−) |
| B03a–g | SQI k = 2/3, weighted, with filterbank, with back | — | k = 1 best; back hurts (R05 7.8) |
| B07 | SQI = peak prominence | CinC 2014 | 15.5 (−) |
| B08 | SQI = agreement between channels | CinC 2014 | 12.3 (≈) |
| **v5** | hybrid A27 (rest, walking) / v4-chest-1 (movement) | — | 12.78 (+), significantly better than v4 |
| **v6 (H3)** | **SQI switching: filterbank + z + MF at rest, z + MF while moving** | — | **11.94, significantly better than v5 and v4. BEST** |

## Accelerometer configuration study (E22, `results/tables/sensor_study.csv`, old hardware)
- **back**: useless for the heart (sitting 5.7; R05 28 BPM) and **harmful as a motion reference** (score 24.9 vs 13.3). Adding it to the cardiac evidence makes things worse. **Excluded.**
- **chest-1**: the best single sensor (v4 on chest-1 only: 11.1 vs 13.4 for all).
- chest-2 and device: weaker during movement but useful as backup and at rest.
- Motion reference: chest + device works as well as all sensors. Only back is harmful.
- v6 handles this automatically: in every window it picks the channel with the best quality.
- New hardware (E41–E43): the back sensor now works, but its step signal is the same as from the chest, so it cannot cancel the noise and adds nothing to the HR.

## K. Neural networks (E21, leave-one-day-out = new-person simulation)
| # | Method | Result |
|---|---|---|
| A18 | 1D CNN (13 channels, 10 s) → distribution over 161 HR bins → HMM (BeliefPPG-style), time-stretch augmentation | score2 12.99. **Rest 4.8, walking 13.7 (−−)**. Fast walking **13.95** and R05 **2.21** (best of all). The network mostly learns "HR ~ motion intensity" rather than measuring the heart |
| A18b | CNN without time-stretch | 15.0, worse: augmentation helps |
| A19 | CNN × v4 (product) | 12.6. The CNN dominates, walking 13.2 (−) |
| A20 | MLP on ACF maps | 19.3 (−−) |
| A21 | MLP × v4 | 19.1 (−−) |
| E30 | v6 + CNN only when steps dominate (D > threshold) | not adopted (user decision: no neural networks in the product) |

## L. Iteration 5: parameter optimisation of v6 (no neural networks)
- Space: 21 parameters (windows 8/10/12 s, channel pools at rest and while moving, k, w2, wh, channel-quality smoothing `q_smooth`, quality-dependent β `beta_q`, rest/move threshold `g_rm`, cadence penalty, tracker, prior). About 330 configurations: 210 random + 2 coordinate-descent passes. Results: `results/tables/tune/`.
- **Best configuration on all data:** score2 **8.00** (v6: 11.94). Almost all of the gain comes from fast walking (17.1 → 9.9), i.e. from one recording, R06. On the test recordings it is **worse** (R05 4.27, R10 3.38 vs 3.45 and 2.53).
- **Honest estimate of the tuning procedure (nested leave-one-day-out): 12.71, worse than v6 (11.94).** That is overfitting.
- **Single changes from v6** (45 variants, `robust_single_changes.csv`): none is better on ≥ 4 of 5 days without hurting the test recordings. Closest: `dpr = 0.6` (3/5 days, R05 −1.07 BPM).
- **Conclusion: the default v6 parameters are a robust optimum.** Further tuning on these 10 recordings fits single recordings instead of improving the algorithm for a new person.
- New mechanisms (`q_smooth`, `beta_q`, k = 2, other windows) gave no robust gain.

## M. New hardware and live (2026-12-04 to 2026-12-09)
| # | Item | Result |
|---|---|---|
| E40 | all methods on R11–R16 (±4 g, sensors on the body), nothing tuned | v6 2.07, v4 2.07, v5 2.10, legacy 10.1 BPM |
| E41–E43 | back sensor as a step reference / noise canceller | no gain |
| E44 | re-tuning with the new data (~500 configurations, `results/tables/tune3/`) | nested 2.47 vs default 2.07: overfitting, defaults kept |
| E45 | streaming engine (`../live/heartsense_live/engine.py`) vs batch v6 | 1.99 vs 2.01 BPM: equivalent |
| live | R17, 15 min with a Polar over BLE | 4.0 BPM all seconds, 2.3 BPM reliable (70% of the time) |
| activity | rule-based sitting / standing / walking / fast walking + steps/min (`../live/heartsense_live/activity.py`) | sitting/standing 94–100% on R07, R08, R14, R15; see `../docs/algorithm.md` |

## N. Iteration 6: full (literature-faithful) implementations (2026-12-09)
Several iteration-4 entries (A05, A06, A10–A13, B01, B02, B04, B05) were shortened versions of the published methods.
They were re-implemented in full, one file per method in `src/full/`, together with every other method from the
literature review. Fidelity audit and results: `docs/FULL_IMPLEMENTATIONS.md`; table: `results/tables/full/summary.csv`.
The iteration-4 "T−" results for the shortened versions should be read as "this adaptation did not help", not as a
verdict on the published method.

| Method (file) | Fidelity | Best mode, NEW MAE (v6 2.07) | Verdict |
|---|---|---|---|
| DTW-SQI fusion, Zia (f22) | R | tail 2.03 (tie) | T0: ties on new hardware, worse on old/live |
| Particle filter (f14) | F\* | native 2.23 (n.s.) | T0/T−: no gain over the grid HMM |
| FastICA (f30), MODWT Skoric (f11), cepstrum Zhu on envelope (f18c) | F/F\*/A | tail 2.22–2.39 | T−; f18c best on fast walking (13.8 vs 17.1), see the follow-up |
| RLS Yu & Liu (f19), comb (f13), TSA (f23), NMF (f27b) | F\*/F/F/A | tail 2.5–2.7 | T− |
| YIN, CEEMDAN, SWIPE′, WFPV offline, EMD, kurtogram, autogram, JOSS, CLIE, NLMS, NLS, MUSIC, TF-mask+NMF, VMD, SHS, TROIKA, SpaMA, template matching, STA/LTA, cross-person template bank | F / F\* / R | 3.1–89 | T− |

Follow-up F31: motion-gated fusion of the cepstral evidence (f18c) into v6.
- Parameters: m_thr 0.6, a 0.75, tuned on DEV only.
- DEV score2: 11.94 → 9.86.
- Held-out MAE difference vs v6 (95% CI):
  - TEST: −0.18 [−0.62; +0.21]
  - NEW: −0.14 [−0.45; +0.08]
  - LIVE: +0.14 [−0.28; +0.58]
- Verdict: T0 candidate. Not significant on independent data. It needs new marching and fast-walking recordings.

### N2. Back sensor revisited (iteration 6b, `src/full/f42_back_sensor.py`)

Five ways of using the back sensor were added to v6 and evaluated on R01–R17, and a back confirmation of the
`reliable` flag was evaluated as well.

**Result: none helps.** The heartbeat is 2–4× less visible on the back. While moving, its hit rate is about 20%,
against 72–83% on the chest.

The only promising variant is K3 at λ = 1, which penalises rhythms that are periodic on the back:
- better on DEV (score2 10.69 vs 11.94), mainly on old marching and fast walking;
- NEW +2.20 BPM and LIVE +2.59 BPM, both significantly worse.

Details: `docs/FULL_IMPLEMENTATIONS.md`, "Back sensor revisited".

### N3. Number of chest sensors (iteration 6c, `experiments/runners/sensor_subsets.py`)

v6 was rebuilt for all 7 subsets of the chest sensors.

| Sensors | OLD | NEW | LIVE |
|---|---|---|---|
| 3 (v6) | 5.19 | 2.07 | 4.06 |
| chest-1 + chest-3 | 5.26 | 2.08 | 4.20 |
| single sensor, best | 5.36 | 2.08 | 4.62 |
| single sensor, worst | 6.92 | 2.30 | 5.32 |

Two well-chosen sensors are practically equivalent to three; one sensor is clearly worse on the live session.
Details: `docs/FULL_IMPLEMENTATIONS.md`.
