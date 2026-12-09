# Results

Error = mean absolute error (MAE) against a Polar H9 strap, in BPM, lag 3 s. "Reliable" = only the seconds the algorithm itself marks as reliable. Details and the full history: [`research/results/reports/TECHNICAL_REPORT.md`](../research/results/reports/TECHNICAL_REPORT.md), [`research/docs/BEST_ALGORITHMS.md`](../research/docs/BEST_ALGORITHMS.md).

## Current hardware (±4 g, sensors on the body), R11–R16, 2026-12-04
Independent test: no parameter was tuned on these files.

| Activity | HR range [BPM] | v6 (this repo) | v6 within ±5 BPM | old algorithm (`live_scg_3`) |
|---|---|---|---|---|
| Sitting | 78–97 | **1.20** | | 1.16 |
| Standing | 74–108 | **2.71** | | 3.14 |
| Walking | 74–122 | **2.19** | 89% | 18.76 |
| Fast walking | 98–138 | **1.56** | 95% | 11.00 |
| **All** | 74–138 | **2.07** | | 10.09 |

Reliable mode: **1.6 BPM over 93% of the time**.

![v6 vs Polar on the new hardware](images/v6_vs_polar_new_hardware.png)

## Live session R17, 2026-12-07
15.5 min in the live app with the strap connected over Bluetooth; sitting, standing, walking and fast walking; HR 75–149 BPM.

| | Value |
|---|---|
| MAE, all seconds | **4.0 BPM** |
| Reliable share of the time | 70% |
| MAE, reliable seconds | **2.3 BPM** |
| Within ±5 BPM | 79% |
| Per detected activity | sitting 2.5 · standing 3.9 · walking 4.1 · fast walking 4.2 |

Most of the error is in the first ~6 minutes (repeated stop/start with the HR jumping 80 ↔ 115 within seconds); after that, including the rise to 149 BPM during fast walking, the estimate follows the strap within a few BPM.

![Live session R17](images/session_plot.png)

## v6.1 (2026-12-09): faster response after a stop or a start
v6.1 uses an 8 s window instead of 10 s for 10 s after a change of motion. It was selected on the old development
recordings and R11–R16 only; the live session R17 was held out. MAE in BPM, difference vs v6 with a 95% block-bootstrap
interval:

| | v6 | v6.1 | Difference |
|---|---|---|---|
| Live session R17 | 4.06 | **3.84** | −0.22 [−0.51; −0.02] |
| R17, seconds with fast HR change (≥ 5 BPM in 5 s) | 6.16 | **5.89** | −0.27 [−0.47; −0.11] |
| Old hardware R01–R10 | 5.19 | 5.14 | −0.05 [−0.09; −0.01] |
| Current hardware R11–R16 | 2.07 | 2.11 | +0.03 [−0.02; +0.10] |

The reliable flag is unchanged.

Several ways of marking more time as reliable were tried:
- lower thresholds;
- a rule that also trusts a stable estimate;
- a logistic model on 10 features;
- hysteresis;
- a third "approximate" level.

None of them covers more time at the same accuracy. In the live session about half of the seconds that are not
reliable really are more than 5 BPM off, so the flag already separates what the signal allows. Details:
[`research/docs/FULL_IMPLEMENTATIONS.md`](../research/docs/FULL_IMPLEMENTATIONS.md), "Iteration 7".

## Old hardware (±2 g, over the shirt), R01–R10
| | Sitting | Standing | Walking | Marching | Fast walking | R05 (HR 123–167) | R10 (walking) |
|---|---|---|---|---|---|---|---|
| **v6** | **1.70** | **2.01** | 2.72 | **10.4** | **17.1** | **3.45** | **2.53** |
| v5 | 1.89 | 2.13 | 2.73 | 11.5 | 18.3 | 4.25 | 2.80 |
| v4 | 2.08 | 2.60 | 2.87 | 14.2 | 18.6 | 4.28 | 3.51 |
| old algorithm | 2.2 | 3.0 | 16.8 | 31.8 | 40.9 | 55.3 | 21.1 |

With sensors over the shirt the heartbeat practically disappears during marching and fast walking; the new mounting fixed that.

## What was tried and did not help
About 50 methods were benchmarked with the same evaluation (`research/docs/ALGORITHM_CATALOG.md`). Highlights:
- **Re-tuning** v6 on more data: better on the tuning data, worse in honest nested validation (2.47 vs 2.07 BPM). Default parameters kept.
- **Back sensor** as a noise or step reference: its step signal equals the chest's, it explains only ~0–15% of the chest 20–60 Hz signal, so subtraction removes nothing useful.
- **Neural networks** (1D CNN, MLP): mostly learn "HR follows motion intensity" instead of measuring the heart; not used.
- **Full re-implementations (iteration 6):** every method from the literature review was re-implemented as published, 30 files and 44 variants (TROIKA, JOSS, WFPV, SpaMA, harmonic NLS/MUSIC, YIN, SWIPE′, Autogram, kurtogram, MODWT, EMD/CEEMDAN/VMD, RLS, template matching, cepstrum fusion …). All of them, together with every earlier method, were compared with v6 on all recordings: none is significantly better. Details: [`research/docs/FULL_IMPLEMENTATIONS.md`](../research/docs/FULL_IMPLEMENTATIONS.md).
- Spectral peak tracking (TROIKA-style), harmonic MUSIC, NLS, spectral subtraction, Viterbi smoothing, step-template subtraction: worse than the autocorrelation approach.

## Activity recognition
| Recording | Truth | Correct |
|---|---|---|
| R07 (old hw) | sitting | 94–100% |
| R08 (old hw) | standing | 94–100% |
| R14 | sitting | 94–100% |
| R15 | standing | 94–100% |
| R13 + R14 + R15 concatenated | mixed | 86% |
| R09 + R07 + R08 concatenated | mixed | 92% |

## Known gaps
- Data from 3 people, mapping recording → person unknown; no leave-one-person-out test yet.
- Current hardware: no marching and no HR above ~150 BPM recorded yet.
- The strap gives integer BPM once a second without RR intervals; part of the remaining ~2 BPM error is the reference itself.
