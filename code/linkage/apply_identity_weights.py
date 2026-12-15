"""Score one previously binned query-record pair with the frozen four-field model."""

import argparse
import json
import math
from pathlib import Path

FIELDS = ("sim_TS", "sim_FM", "sim_DR", "sim_FMD")
LEVELS = (-1, 0, 1, 2)
CONFIG = Path(__file__).resolve().parents[2] / "data" / "identity_weights.json"


def load_weights(path=CONFIG):
    """Read JSON levels as integers for use with the four comparison fields."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if set(data) != set(FIELDS):
        raise ValueError("Expected the four identity fields")
    for field in FIELDS:
        if set(data[field]) != set(map(str, LEVELS)):
            raise ValueError(f"Expected levels -1, 0, 1 and 2 for {field}")
        if not all(type(w) in (int, float) and math.isfinite(w) for w in data[field].values()):
            raise ValueError(f"Invalid weight for {field}")
    return {f: {k: data[f][str(k)] for k in LEVELS} for f in FIELDS}


def score(levels, weights):
    """Sum log likelihood ratios in the original field order, without rounding."""
    if len(levels) != len(FIELDS):
        raise ValueError("Supply one integer level for each of TS-cc, FM-cc, DR and FM-dist")
    total = 0.0
    for field, level in zip(FIELDS, levels):
        if type(level) is not int or level not in LEVELS:
            raise ValueError(f"Invalid level for {field}")
        total += weights[field][level]
    return total


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("levels", type=int, choices=LEVELS, nargs=4, metavar="LEVEL",
                        help="TS-cc, FM-cc, DR and FM-dist in order (-1 missing, 0 low, 1 middle, 2 high)")
    print(score(parser.parse_args().levels, load_weights()))
