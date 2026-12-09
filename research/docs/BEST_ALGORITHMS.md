# Best algorithms

Status 2026-12-09. All of them work without a reference strap and without any training on the wearer.

| Rank | Algorithm | Code | Status |
|---|---|---|---|
| **1** | **SCT v6.1** = v6 + an 8 s window for 10 s after a change of motion (iteration 7). Live R17 3.84 vs 4.06 BPM (−0.22 [−0.51; −0.02]); other groups unchanged within ±0.05 | `src/bench/v61.py`; streaming `../live/heartsense_live/engine.py` (E46: same accuracy) | **best** |
| **1a** | **SCT v6 (H3)**: in every 10 s window use the single best-quality channel ("SQI switching", idea from PhysioNet/CinC 2014). At rest the choice is among an 8-band filterbank + z axes + matched filter; when moving among the z axes (chest-1, chest-2, device) + matched filter. Back sensor not used. `reliable` flag: D ≤ 0.6 and conf ≥ **0.35** | `src/bench/v6.py` (`variant="H3"`); streaming version `../live/heartsense_live/engine.py` | **best**; streaming version verified (same accuracy, E45) |
| **2** | **SCT v5**: motion-dependent hybrid (autogram + πCA at rest and walking, v4 with chest-1 only during intense movement) | `src/bench/v5.py` | second |
| historical | **SCT v4** `HREngine` | `src/engine/hr_engine.py` | first streaming version |

## Old hardware: 10 recordings (R01–R10), all seconds, MAE in BPM
| | Sitting | Standing | Walking | Marching | Walk fast | Stand_sit | R05 | R10 |
|---|---|---|---|---|---|---|---|---|
| **v6** | **1.70** | **2.01** | 2.72 | **10.4** | **17.1** | **8.1** | **3.45** | **2.53** |
| v5 | 1.89 | 2.13 | 2.73 | 11.5 | 18.3 | 10.4 | 4.25 | 2.80 |
| v4 | 2.08 | 2.60 | 2.87 | 14.2 | 18.6 | 10.8 | 4.28 | 3.51 |

**MAE differences (95% CI, 60 s block bootstrap):**
- v6 − v5: ALL **−0.51 [−0.92; −0.18]**, sitting −0.19, standing −0.11, fast walking −1.16, stand_sit −2.21.
- v6 − v4: ALL **−1.35 [−2.16; −0.69]**, marching −3.86, fast walking −1.53.

**"Reliable only" mode at the same coverage (~58%):**

| | MAE | Wrong readings (> 10 BPM) flagged as reliable |
|---|---|---|
| v6 (conf ≥ 0.35) | 1.82 | 0.82% |
| v5 (conf ≥ 0.30) | 2.13 | 1.48% |

**Cold start while walking:** v6 0% of starts locked on a wrong value, v4 and v5 2%.

**Caveat:** v6 was chosen among ~45 variants on the same 10 recordings (risk of optimism). In its favour:
- it improves 8 of 10 recordings,
- it improves both test recordings,
- it is simple (channel selection, no extra parameters tuned on the data).

## New hardware: R11–R16 (2026-12-04, ±4 g, sensors on the body), independent test, nothing tuned
| | Sitting | Standing | Walking | Walk fast | All |
|---|---|---|---|---|---|
| **v6** | **1.20** | 2.71 | **2.19** | **1.56** | **2.07** |
| v4 | 1.29 | 2.49 | 2.25 | 1.69 | 2.07 |
| v5 | 1.20 | 2.60 | 2.27 | 1.84 | 2.10 |
| legacy (`live_scg_3`) | 1.16 | 3.14 | 18.76 | 11.00 | 10.09 |

On the new hardware all modern variants are practically equal; v6 stays the default. Reliable mode: 1.6 BPM over 93% of the time.
Live session R17 (2026-12-07, 15 min, HR 75–149, live app with a Polar strap over BLE): MAE 4.0 BPM, reliable 2.3 BPM over 70% of the time.

## Parameter optimisation (iterations 5 and E44)
- ~330 configurations on the old data: the best one on all data scored 8.00 but was overfitted (honest nested estimate 12.71, worse on the test files).
- ~500 configurations with the new data: nested leave-one-file-out 2.47 vs default 2.07 BPM.
- No single parameter change improves v6 robustly. **The v6 parameters stay unchanged.**
