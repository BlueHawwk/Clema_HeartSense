"""Reference: v6 (H3), unchanged - imported from src/bench/v6.py and passed through the same tail."""
from src.bench import v6
from src.full.common import Result

SOURCE = "this project (docs/BEST_ALGORITHMS.md)"
NOTES = "unchanged reference"


def run(ctx):
    F, has, _ = v6.evidence(ctx.c, "H3")
    return Result(native=None, evidence=F, has=has)


VARIANTS = {"v6_H3": run}
