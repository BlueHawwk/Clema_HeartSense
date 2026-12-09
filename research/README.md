# Research

Offline research behind the heart-rate algorithm: data inventory, baseline reproduction of the old code, ~50 methods benchmarked under one protocol, every literature method re-implemented in full and compared with v6 (92 variants), parameter optimisation, and the evaluation on the new hardware and the live session.

**Start here:** [`docs/BEST_ALGORITHMS.md`](docs/BEST_ALGORITHMS.md) (which algorithm is best and by how much) · [`results/reports/TECHNICAL_REPORT.md`](results/reports/TECHNICAL_REPORT.md) (the whole story) · [`EXPERIMENT_STATE.md`](EXPERIMENT_STATE.md) (current state, how to resume).

## Setup
```
python -m pip install -r requirements.txt
python scripts/unpack_data.py           # ../data/recordings/*.zip -> data/raw/ (SHA-256 verified)
python -m tests.test_loader             # loader check on all recordings
```
Run scripts from this folder, e.g. `python -I experiments/runners/final_v6_table.py`. Many runners first need the feature cache: `python -I experiments/runners/bench_build.py` (writes `data/processed/`, ~270 MB, git-ignored).

## Layout
| Path | Content |
|---|---|
| `src/data/` | loader for the 6 CSV schemas (zeros → missing, segments, activity intervals) |
| `src/evaluation/` | metrics (MAE, ±5/±10 BPM, coverage, bootstrap), Polar lag |
| `src/methods/` | iterations 1–3: spectral tracker SCT-ACF v1, physiological prior v3, v4 |
| `src/bench/` | iteration 4+: shared feature cache and ~50 algorithms, **`v6.py` = best algorithm** |
| `src/full/` | iteration 6: literature methods re-implemented in full, one file each (f01–f30), plus bridges that run the iteration-4/5 methods (f40) and project ideas (f41) on all recordings; see `docs/FULL_IMPLEMENTATIONS.md` |
| `src/engine/` | first streaming engine (v4); the current streaming engine is `../live/heartsense_live/engine.py` |
| `experiments/runners/` | one script per experiment (E01–E45); `experiments/configs/` frozen configurations and protocol |
| `experiments/history/registry.csv` | log of every run |
| `tests/` | loader check, unit checks of the full implementations (`python -m unittest tests.test_full_units`) |
| `results/tables/` | all result tables (CSV), `full/` = iteration 6 (`summary.csv`, `report.txt`; per-second frames are git-ignored); `results/figures/`, `results/plots/` figures |
| `results/reports/` | technical report, coverage curves, reliability rule |
| `results/baseline/` | reproduction of the old algorithm `live_scg_3.py` |
| `legacy/` | the old code as delivered (`original_files/`) and with the one-line syntax fix |
| `models/best_models/` | generic heartbeat template of v4 |
| `data/original_inventory/` | manifest and SHA-256 of every recording; `data/metadata/` segments and activity intervals |
| `docs/` | audit, plan, literature, hypotheses, algorithm catalogue, open questions |
| `scripts/` | data unpacking, profiling and manifest building, v4 live tool |

## Protocol (short)
- Reference: Polar H9, 1 Hz, lag −3 s frozen before any tuning.
- Validation by session / day (nested leave-one-session-out, leave-one-day-out); R05 and R10 were the closed test set (used several times since, no longer independent); R11–R16 were an independent test of the frozen methods.
- Activity labels are only used for reporting; the estimator never sees them.
- 95% confidence intervals by 60 s block bootstrap.

## Note on the tables
`results/tables/tune/` and `tune3/` hold only the summaries of the parameter searches; the ~860 per-configuration result files were left out of the repository (they are reproducible with `tune_search*.py`).
