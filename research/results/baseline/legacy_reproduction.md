# Legacy reproduction: `live_scg_3.py`

**Original version:** `legacy/original_files/live_scg_3.py` (does not compile).
**Version that is run:** `legacy/live_scg_3_fixed.py`. The only difference is an added `"""` before `import sys` (1-line diff).
**Runner:** `experiments/runners/run_legacy.py`, evaluation `eval_legacy.py`. Metrics: `legacy_metrics.csv`, estimates: `legacy_estimates.csv`.

## Differences from the original replay
- **D1:** input comes from the unified loader. The original replay took the first 13 columns, which is wrong for schemas R02–R06. NaN is converted back to 0.000 so that the legacy logic works.
- **D2:** segments are cut at holes > 0.1 s (like `Feed`) and at backward time jumps.
- **D3:** the RLS loop (preview only) is skipped. Identical HR output verified on R05, first 120 s (`--verify`: True).

## Check of the README numbers

| README | Reproduction | Comment |
|---|---|---|
| Walking, 4 sensors: 4.3 BPM | R01: **4.23 BPM** | matches (R01 is probably the README recording) |
| Sitting: 1.1 BPM | R07: 2.17 BPM | the 10-minute README recording is not available; R07 is a different, 22-minute recording |
| PNG marching v3: 16.6 | R04: **16.64** | matches |

The legacy parameters were tuned on the same recordings (in-sample), so the rest results are optimistic.

## Legacy results on all data (display output, lag 0)

Sitting 2.2 | standing 3.0 | walking 16.8 | marching 31.8 | walk_fast 40.9 | R05 55.3. The `BPM_MAX = 200` variant and the sensor variants from the README do not change the picture (`legacy_metrics.csv`).

## Main causes of the legacy errors
- locking onto low values (bias −15 to −65 BPM) during movement;
- grid limited to 150 BPM;
- σ = 1 BPM/s;
- ACF over all axes (the X and Y axes mostly carry the step).
