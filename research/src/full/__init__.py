"""Full (literature-faithful) implementations of the methods that were only tested in simplified form in iteration 4.

One file per method (fNN_*.py). Every module exposes VARIANTS = {name: function(ctx) -> Result} plus SOURCE and
NOTES (deviations from the publication and why). The shared harness is common.py; the runner is
experiments/runners/full_run.py. v6 (src/bench/v6.py) is NOT modified; it is only evaluated as the reference.
"""
