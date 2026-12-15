"""Recalculate the two classical contrast families from 560 aggregate repeat means."""
import csv
import itertools
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[3] / "data/followup/classical_replay"
DATASETS = ("Stieger2021", "SHU-MI")
MODELS = ("CSP+LDA", "TS+LR")
ARMS = "NUOABCD"
FAMILIES = (("B-A", "D-C"), ("U-N", "O-N", "O-U"))
METRICS = ("estimate", "lo", "hi", "sim_lo", "sim_hi", "lp", "lp_lo", "lp_hi")
REPEATS = 20
TOLERANCE = 1e-10


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load(name, keys, fields, expected):
    records = {}
    with (ROOT / name).open(encoding="utf8", newline="") as file:
        reader = csv.DictReader(file)
        require(reader.fieldnames == [*keys, *fields], f"Unexpected columns in {name}")
        for row in reader:
            require(None not in row and None not in row.values(), f"Malformed row in {name}")
            key = tuple(row[k] for k in keys)
            require(key not in records and key in expected, f"Duplicate or unknown key {key}")
            numbers = np.array([float(row[f]) for f in fields], dtype=np.float64)
            require(np.isfinite(numbers).all(), f"Nonfinite values for {key}")
            records[key] = numbers
    require(records.keys() == expected, f"Incomplete grid in {name}")
    return records


def check():
    values = load("repeat_means.csv", ("dataset", "model", "condition", "repeat_index"),
                  ("accuracy", "lp"), set(itertools.product(DATASETS, MODELS, ARMS, map(str, range(REPEATS)))))
    for key, (accuracy, lp) in values.items():
        require(0 <= accuracy <= 100 and lp <= 0, f"Invalid accuracy or log probability for {key}")
    records = load("effects.csv", ("dataset", "model", "comparison"), METRICS,
                   set(itertools.product(DATASETS, MODELS, itertools.chain(*FAMILIES))))

    # Bootstrap multiplicities preserve all pairings within a dataset. The same
    # draws apply to both families, each with its own simultaneous critical values.
    weights = {}
    for i, ds in enumerate(DATASETS):
        rng = np.random.Generator(np.random.PCG64(2026121501 + i))
        samples = rng.integers(REPEATS, size=(10000, REPEATS))
        weights[ds] = np.column_stack([(samples == j).sum(axis=1) for j in range(REPEATS)]) / REPEATS

    radii, critical, sensitivity, errors = [], [], [], []
    for pairs in FAMILIES:
        estimates, boot = {}, {}
        for ds, model in itertools.product(DATASETS, MODELS):
            arms = {a: np.stack([values[ds, model, a, str(j)] for j in range(REPEATS)]) for a in ARMS}
            for pair in pairs:
                left, right = pair.split("-")
                k = ds, model, pair
                diff = arms[left] - arms[right]
                estimates[k] = diff.mean(axis=0)
                boot[k] = weights[ds] @ diff
        deviation = np.stack([abs(boot[k][:, 0] - estimates[k][0]) for k in estimates])
        scales = np.array([np.std(boot[k][:, 0], ddof=1) for k in estimates])
        require(np.isfinite(scales).all() and (scales > 0).all(),
                "Standardized bands require finite, positive bootstrap standard deviations")
        radius = float(np.percentile(deviation.max(axis=0), 95))
        cutoff = float(np.percentile((deviation / scales[:, None]).max(axis=0), 95))
        require(np.isfinite([radius, cutoff]).all(), "Nonfinite simultaneous critical value")
        radii.append(radius)
        critical.append(cutoff)
        for (k, (ba, lp)), se in zip(estimates.items(), scales):
            (lo, lp_lo), (hi, lp_hi) = np.percentile(boot[k], [2.5, 97.5], axis=0)
            rebuilt = np.array([ba, lo, hi, ba - radius, ba + radius, lp, lp_lo, lp_hi])
            error = float(np.max(np.abs(records[k] - rebuilt)))
            require(np.isfinite(error) and error < TOLERANCE, f"Reconstruction failed for {k}: {error}")
            errors.append(error)
            limits = [float(ba - cutoff * se), float(ba + cutoff * se)]
            require(np.isfinite(limits).all(), f"Nonfinite standardized interval for {k}")
            sensitivity.append([*k, *limits])

    return dict(accepted=True, repeat_means=len(values), contrasts=len(records),
                max_error=max(errors), radii=radii, critical=critical, standardized=sensitivity)


if __name__ == "__main__":
    print(json.dumps(check(), allow_nan=False))
