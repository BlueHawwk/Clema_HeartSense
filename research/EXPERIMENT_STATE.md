# EXPERIMENT_STATE

> **Best algorithm: SCT v6.1**, `src/bench/v61.py` (v6 `H3` + an 8 s window after a change of motion). Works for a new person without a reference strap and without training on the wearer. Streaming version: `../live/heartsense_live/engine.py` (identical accuracy). A new candidate has to beat it in the same protocol to replace it. Overview: `docs/BEST_ALGORITHMS.md`.

**Current stage (2026-12-09):** v6 runs live on a PC (`../live/`), tested on a 15-minute live session (R17). Next possible steps: C port for the ESP32, recordings of marching and HR > 140 on the new hardware, more people.

## History of the iterations
| Iteration | Result | Where |
|---|---|---|
| 1 (2026-12-04) | audit → baseline → exploration → literature → experiments E01–E08 → closed test E09. SCT-ACF v1: TEST R10 walking 3.0 (legacy 21.1), R05 5.0 (legacy 55.3) | `results/reports/TECHNICAL_REPORT.md` |
| 2 | marching / fast walking: SCT-ACF v3 with a physiological prior (`final_sct_v3.json`). Rejected later: the prior learned from 3 people does not generalise (E15) | report, "ITERATION 2" |
| 3 | new person without a strap: SCT-ACF v4 (`final_sct_v4.json`, `exp19_v4.py`), generic beat template, nothing learned from the Polar | report, "ITERATION 3" |
| deployment | streaming engine v4 (`src/engine/hr_engine.py`) | `docs/DEPLOYMENT_V4.md` |
| 4 | benchmark of ~50 methods with the same decision tail (A00–A29, B01–B08, NN) → v5 and **v6** | `docs/ALGORITHM_CATALOG.md` J–K |
| 5 | parameter optimisation of v6: no robust gain, defaults kept | catalog L |
| new hardware (R11–R16) | ±4 g, sensors on the body: v6 2.07 BPM (legacy 10.1); back sensor adds nothing | report, "NEW HARDWARE" |
| E44 | re-tuning with the new data: no robust gain | report |
| E45 | streaming v6 = batch v6 (1.99 vs 2.01 BPM) | report |
| 6 (2026-12-09) | every literature method re-implemented in full (44 variants), plus all iteration-4/5 methods and project ideas, compared with v6 on R01–R17: nothing significantly better. Candidate F31 (v6 + cepstrum while moving) unresolved | `docs/FULL_IMPLEMENTATIONS.md`, catalog N |
| 7 (2026-12-09) | transitions and reliability: v6.1 (8 s window for 10 s after a change of motion) R17 4.06 → 3.84 BPM, selected on DEV + NEW only; reliable flag unchanged (no rule covers more time at equal accuracy) | `docs/FULL_IMPLEMENTATIONS.md`, "Iteration 7" |
| live (R17) | 15 min live with a Polar over BLE: 4.0 BPM, reliable 2.3 BPM over 70% | `docs/BEST_ALGORITHMS.md` |

## Facts from the user
- The recordings come from **3 different people**; the recording → person mapping is unknown.
- Target platform: ESP32/STM or PC. Polar H9: no RR intervals.
- **Deployment: any new person, no strap and no learning on their data.** No neural networks for the final product.

## Rules to keep
- TEST (R05, R10) has already been used several times; it is no longer independent. Methods must not be selected on TEST.
- The Polar lag of −3 s is frozen (`experiments/configs/protocol.json`).
- Raw data are immutable; copies are extracted from `../data/recordings` and verified by SHA-256.

## Open tasks
1. Marching and fast walking with HR > 140 on the new hardware (no recordings yet); they also decide candidate F31 (`experiments/runners/fusion_v6_cepstrum.py`).
2. C port (ESP32): reference implementation + bit-exact comparison with Python.
3. If the recording → person mapping becomes known: leave-one-person-out validation.

## Resume
```
python scripts/unpack_data.py                              # extract ../data/recordings into data/raw (checksums verified)
python -I tests/test_loader.py                             # loader + cache
python -I experiments/runners/bench_build.py               # feature cache for the benchmark (data/processed/bench)
python -I experiments/runners/final_v6_table.py            # v6 on all recordings, per-file and per-activity table
python -I experiments/runners/new12_eval.py                # new-hardware evaluation (R11-R16)
python -I experiments/runners/verify_live_v6.py            # streaming engine vs batch v6 (E45, historical)
python -I experiments/runners/verify_live_v61.py           # streaming engine vs batch v6.1 (E46)
```
