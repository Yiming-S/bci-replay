#!/usr/bin/env python3
"""Recreate identity-replay effect summaries from the 720 cohort-repeat values.

Requires Python 3 and NumPy >= 1.22. The input contains the fixed-archive,
equal-user/equal-stage effects; no trial probabilities or model files are used.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import math
from pathlib import Path

import numpy as np

DATASETS = ("Stieger2021", "SHU_MI")
MODELS = ("REVE", "EEGNet")
CONTRASTS = ("FS2_minus_Random2", "FS2_minus_RandomMatched2", "FS2_minus_SimilarityMatched2")
ROLES = (("component", "REVE"), ("component", "EEGNet"), ("model_difference", "EEGNet_minus_REVE"))
METRICS = ("bacc", "logprob")
REPETITIONS = 20
RESAMPLES = 10000
CHECK_TOLERANCE = 1e-10
SCOPE = "conditional_fixed_archive_users_stages_and_starting_model_family"
KEY = ("dataset", "role", "learner", "contrast", "metric")
STAGES = {"Stieger2021": "3,4,5,6", "SHU_MI": "3,4"}
USERS = {"Stieger2021": 42, "SHU_MI": 25}
VALUE_COLUMNS = ("estimate", "pointwise95_lo", "pointwise95_hi", "repeat_sd", "repeat_mc_se",
                 "old_three_ba95_lo", "old_three_ba95_hi", "combo_three_ba95_lo", "combo_three_ba95_hi",
                 "global_eighteen_ba95_lo", "global_eighteen_ba95_hi")
FIELDS = (*KEY, "unit", "estimate", "pointwise95_lo", "pointwise95_hi", "repeat_sd", "repeat_mc_se",
          "users", "stages", "repetitions", "primary", "old_three_ba95_lo", "old_three_ba95_hi",
          "combo_three_ba95_lo", "combo_three_ba95_hi", "global_eighteen_ba95_lo", "global_eighteen_ba95_hi",
          "interval_scope", "population_coverage_validated", "p_values_assigned", "registered_labels_assigned")


def require(condition, message):
    if not bool(condition):
        raise ValueError(message)


def effect_keys():
    return tuple((dataset, role, learner, contrast, metric)
                 for dataset in DATASETS for metric in METRICS
                 for role, learner in ROLES for contrast in CONTRASTS)


def bootstrap_seed(dataset):
    if dataset == "Stieger2021":
        return 20261019
    require(dataset == "SHU_MI", "Unknown dataset")
    raw = json.dumps([20261019, "identity_cross_bootstrap", "SHU_MI"],
                     separators=(",", ":"), ensure_ascii=True).encode("ascii")
    seed = int.from_bytes(hashlib.sha256(raw).digest()[:16], "big")
    # Keep the 128-bit seed as an integer; binary64 conversion changes it.
    require(seed == 81396336798382591414557592723088352676, "SHU seed namespace differs")
    return seed


def finite_float(text, name):
    value = float(text)
    require(math.isfinite(value), "Nonfinite " + name)
    return value


def load_repeats(path):
    expected = set(effect_keys())
    values = {key: {} for key in expected}
    with Path(path).open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        fields = set(reader.fieldnames or ())
        repeat_columns = fields & {"repeat_index", "rep"}
        require(set((*KEY, "unit", "effect")) <= fields and len(repeat_columns) == 1,
                "Repeat file needs one repeat_index column (legacy rep is also accepted)")
        repeat_column = next(iter(repeat_columns))
        count = 0
        for row in reader:
            key = tuple(row[name] for name in KEY)
            require(key in expected, "Unexpected dataset/model/contrast/metric key")
            require(row[repeat_column] in tuple(str(r) for r in range(REPETITIONS)), "Repeat must be an integer from 0 to 19")
            repeat = int(row[repeat_column])
            require(repeat not in values[key], "Duplicate repeat key")
            require(row["unit"] == ("percentage_points" if key[-1] == "bacc" else "nats"), "Effect unit differs")
            values[key][repeat] = finite_float(row["effect"], "repeat effect")
            count += 1
    require(count == 720 and all(set(value) == set(range(REPETITIONS)) for value in values.values()),
            "Expected all 36 effect keys with 20 repeats each")
    vectors = {key: np.asarray([value[r] for r in range(REPETITIONS)], dtype=np.float64)
               for key, value in values.items()}
    for dataset, contrast, metric in itertools.product(DATASETS, CONTRASTS, METRICS):
        direct = vectors[(dataset, "model_difference", "EEGNet_minus_REVE", contrast, metric)]
        difference = (vectors[(dataset, "component", "EEGNet", contrast, metric)]
                      - vectors[(dataset, "component", "REVE", contrast, metric)])
        require(float(np.max(np.abs(direct - difference))) <= CHECK_TOLERANCE,
                "Direct model vector differs from paired EEGNet-minus-REVE effects")
    return vectors


def summarize(vectors):
    require(set(vectors) == set(effect_keys()), "Incomplete effect family")
    indices = {dataset: np.random.default_rng(bootstrap_seed(dataset)).integers(
        0, REPETITIONS, size=(RESAMPLES, REPETITIONS)) for dataset in DATASETS}
    require(not np.array_equal(indices["Stieger2021"], indices["SHU_MI"]), "Dataset bootstrap indices must be independent")
    rows, centered = {}, {}
    for key in effect_keys():
        vector = np.asarray(vectors[key], dtype=np.float64)
        require(vector.shape == (REPETITIONS,) and np.isfinite(vector).all(), "Invalid repeat vector")
        dataset, role, learner, contrast, metric = key
        estimate = float(np.mean(vector))
        bootstrap = np.mean(vector[indices[dataset]], axis=1)
        low, high = np.quantile(bootstrap, [.025, .975], method="linear")
        deviation = float(np.std(vector, ddof=1))
        rows[key] = dict(zip(KEY, key), unit="percentage_points" if metric == "bacc" else "nats",
            estimate=estimate, pointwise95_lo=float(low), pointwise95_hi=float(high),
            repeat_sd=deviation, repeat_mc_se=deviation / math.sqrt(REPETITIONS),
            users=USERS[dataset], stages=STAGES[dataset], repetitions=REPETITIONS, primary=metric == "bacc",
            old_three_ba95_lo=None, old_three_ba95_hi=None, combo_three_ba95_lo=None, combo_three_ba95_hi=None,
            global_eighteen_ba95_lo=None, global_eighteen_ba95_hi=None, interval_scope=SCOPE,
            population_coverage_validated=False, p_values_assigned=False, registered_labels_assigned=False)
        if metric == "bacc":
            centered[key] = bootstrap - estimate
    require(len(centered) == 18, "Primary family must contain twelve component and six model-difference BA effects")
    maximum = np.max(np.abs(np.column_stack(list(centered.values()))), axis=1)
    global_radius = float(np.quantile(maximum, .95, method="linear"))
    for key in centered:
        rows[key]["global_eighteen_ba95_lo"] = rows[key]["estimate"] - global_radius
        rows[key]["global_eighteen_ba95_hi"] = rows[key]["estimate"] + global_radius
    for dataset, learner in itertools.product(DATASETS, MODELS):
        keys = [(dataset, "component", learner, contrast, "bacc") for contrast in CONTRASTS]
        maximum = np.max(np.abs(np.column_stack([centered[key] for key in keys])), axis=1)
        radius = float(np.quantile(maximum, .95, method="linear"))
        for key in keys:
            estimate = rows[key]["estimate"]
            rows[key]["combo_three_ba95_lo"], rows[key]["combo_three_ba95_hi"] = estimate - radius, estimate + radius
            if (dataset, learner) == ("Stieger2021", "REVE"):
                rows[key]["old_three_ba95_lo"], rows[key]["old_three_ba95_hi"] = estimate - radius, estimate + radius
    return [rows[key] for key in effect_keys()]


def compare(rows, accepted_path):
    expected = {tuple(row[name] for name in KEY): row for row in rows}
    observed = {}
    with Path(accepted_path).open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        require(set(FIELDS) <= set(reader.fieldnames or ()), "Accepted summary lacks required columns")
        for row in reader:
            key = tuple(row[name] for name in KEY)
            require(key in expected and key not in observed, "Unexpected or duplicate accepted summary key")
            observed[key] = row
    require(set(observed) == set(expected), "Accepted summary must contain all 36 effect keys")
    maximum_error = 0.
    for key, row in expected.items():
        accepted = observed[key]
        for name in VALUE_COLUMNS:
            if row[name] is None:
                require(accepted[name].strip().lower() in ("", "nan"), "Unassigned interval must remain empty")
            else:
                difference = abs(finite_float(accepted[name], name) - row[name])
                maximum_error = max(maximum_error, difference)
                require(difference <= CHECK_TOLERANCE, "Accepted summary differs: " + name)
        for name in ("unit", "stages", "interval_scope"):
            require(accepted[name] == row[name], "Accepted summary scope differs: " + name)
        for name in ("users", "repetitions"):
            require(accepted[name] == str(row[name]), "Accepted summary grid differs: " + name)
        for name in ("primary", "population_coverage_validated", "p_values_assigned", "registered_labels_assigned"):
            require(accepted[name].lower() == str(row[name]).lower(), "Accepted summary classification differs: " + name)
    return maximum_error


def write_summary(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({name: format(value, ".17g") if isinstance(value, float) else value
                             for name, value in row.items()})
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=Path, required=True, help="720-row cohort-repeat effect CSV")
    parser.add_argument("--output", type=Path, required=True, help="Recreated 36-row summary CSV")
    parser.add_argument("--check", type=Path, help="Accepted contrast CSV; require maximum absolute error <= 1e-10")
    args = parser.parse_args()
    require(args.repeats.resolve() != args.output.resolve(), "Output must differ from the repeat input")
    require(args.check is None or args.check.resolve() != args.output.resolve(), "Output must differ from the accepted comparison")
    rows = summarize(load_repeats(args.repeats))
    error = compare(rows, args.check) if args.check is not None else None
    write_summary(args.output, rows)
    print(json.dumps(dict(rows=len(rows), primary_ba_family=18, secondary_lp_quantities=18,
        maximum_absolute_error=error, interval_scope=SCOPE), sort_keys=True))


if __name__ == "__main__":
    main()
