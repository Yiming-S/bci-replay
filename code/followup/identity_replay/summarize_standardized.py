#!/usr/bin/env python3
"""Recreate the fixed-SE standardized 18-effect sensitivity from saved repeats.

Requires Python 3 and NumPy >=1.22. This is an exploratory sensitivity analysis
of repeated runs on fixed archives and starting-model families. It preserves the
original common-radius primary analysis and all original registered inferences.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import numpy as np

KEY = ("dataset", "role", "learner", "contrast", "metric")
DATASETS = ("Stieger2021", "SHU_MI")
ROLES = (("component", "REVE"), ("component", "EEGNet"), ("model_difference", "EEGNet_minus_REVE"))
CONTRASTS = ("FS2_minus_Random2", "FS2_minus_RandomMatched2", "FS2_minus_SimilarityMatched2")
TOL = 1e-10
SCOPE = "conditional_fixed_archive_users_stages_and_starting_model_family"
FIELDS = (*KEY, "unit", "estimate", "fixed_repeat_se", "original_pointwise95_lo", "original_pointwise95_hi",
          "original_common_radius", "original_simultaneous95_lo", "original_simultaneous95_hi", "standardized_critical_value",
          "standardized_half_width", "standardized_simultaneous95_lo", "standardized_simultaneous95_hi", "standardized_zero_status",
          "repetitions", "family_size", "interval_scope", "exploratory_sensitivity", "population_coverage_validated", "registered_label_assigned")

def require(condition, message):
    if not bool(condition):
        raise ValueError(message)

def seed(dataset):
    if dataset == "Stieger2021":
        return 20261019
    raw = json.dumps([20261019,"identity_cross_bootstrap","SHU_MI"], separators=(",",":"), ensure_ascii=True).encode("ascii")
    return int.from_bytes(hashlib.sha256(raw).digest()[:16], "big")

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--check", type=Path)
    args = parser.parse_args()
    require(args.output.resolve() != args.repeats.resolve(), "Output must differ from saved inputs")
    require(args.check is None or args.output.resolve() != args.check.resolve(), "Output must differ from accepted summary")
    keys = tuple((d,r,l,c,"bacc") for d in DATASETS for r,l in ROLES for c in CONTRASTS)
    grouped = {key:{} for key in keys}
    with args.repeats.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        repeat_columns = set(reader.fieldnames or ()) & {"repeat_index", "rep"}
        require(len(repeat_columns) == 1, "Require one repeat_index column (legacy rep is accepted)")
        repeat_column = next(iter(repeat_columns))
        all_rows = list(reader)
    require(len(all_rows) == 720, "Expected all 720 original cohort-repeat effects")
    for row in all_rows:
        if row["metric"] != "bacc":
            continue
        key = tuple(row[k] for k in KEY)
        require(key in grouped and row["unit"] == "percentage_points", "Unexpected effect key or unit")
        rep = int(row[repeat_column])
        require(str(rep) == row[repeat_column] and rep in range(20) and rep not in grouped[key], "Invalid or duplicate repeat")
        value = float(row["effect"])
        require(math.isfinite(value), "Nonfinite repeat effect")
        grouped[key][rep] = value
    vectors = {}
    for key in keys:
        require(set(grouped[key]) == set(range(20)), "Incomplete repeat vector")
        vectors[key] = np.array([grouped[key][r] for r in range(20)], dtype=np.float64)
    for d in DATASETS:
        for c in CONTRASTS:
            actual = vectors[(d,"model_difference","EEGNet_minus_REVE",c,"bacc")]
            expected = vectors[(d,"component","EEGNet",c,"bacc")] - vectors[(d,"component","REVE",c,"bacc")]
            require(np.max(np.abs(actual-expected)) <= TOL, "Model differences must retain within-dataset pairing")
    indices = {d:np.random.default_rng(seed(d)).integers(0,20,size=(10000,20)) for d in DATASETS}
    require(not np.array_equal(indices[DATASETS[0]],indices[DATASETS[1]]), "Dataset index matrices must be independent")
    estimates = np.array([np.mean(vectors[k]) for k in keys])
    ses = np.array([np.std(vectors[k],ddof=1)/math.sqrt(20) for k in keys])
    require(np.isfinite(ses).all() and np.all(ses > 0), "All fixed standard errors must be positive and finite")
    bootstraps = np.column_stack([np.mean(vectors[k][indices[k[0]]],axis=1) for k in keys])
    centered = bootstraps-estimates[None,:]
    radius = float(np.quantile(np.max(np.abs(centered),axis=1),.95,method="linear"))
    critical = float(np.quantile(np.max(np.abs(centered)/ses[None,:],axis=1),.95,method="linear"))
    require(abs(radius-0.5651040722685059) <= TOL, "Original 18-effect common radius does not reproduce")
    rows = []
    for j,key in enumerate(keys):
        estimate,se = float(estimates[j]),float(ses[j])
        pointlo,pointhi = map(float,np.quantile(bootstraps[:,j],[.025,.975],method="linear"))
        half = critical*se
        lo,hi = estimate-half,estimate+half
        status = "above_zero_in_standardized_sensitivity" if lo>0 else ("below_zero_in_standardized_sensitivity" if hi<0 else "includes_zero")
        rows.append(dict(zip(KEY,key),unit="percentage_points",estimate=estimate,fixed_repeat_se=se,
            original_pointwise95_lo=pointlo,original_pointwise95_hi=pointhi,original_common_radius=radius,
            original_simultaneous95_lo=estimate-radius,original_simultaneous95_hi=estimate+radius,
            standardized_critical_value=critical,standardized_half_width=half,
            standardized_simultaneous95_lo=lo,standardized_simultaneous95_hi=hi,standardized_zero_status=status,
            repetitions=20,family_size=18,interval_scope=SCOPE,exploratory_sensitivity=True,
            population_coverage_validated=False,registered_label_assigned=False))
    maximum_error = 0.0
    if args.check:
        with args.check.open(newline="", encoding="utf-8") as handle:
            accepted = list(csv.DictReader(handle))
        require(len(accepted)==18 and [tuple(r[k] for k in KEY) for r in accepted]==list(keys), "Accepted family/order differs")
        for actual,expected in zip(rows,accepted):
            for name,value in actual.items():
                if isinstance(value,float):
                    error = abs(value-float(expected[name]))
                    maximum_error=max(maximum_error,error)
                    require(error<=TOL,"Accepted result differs: "+name)
                else:
                    require(str(value).lower()==expected[name].lower(),"Accepted metadata differs: "+name)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open("w",newline="",encoding="utf-8") as handle:
        writer=csv.DictWriter(handle,fieldnames=FIELDS,lineterminator="\n")
        writer.writeheader()
        writer.writerows({k:format(v,".17g") if isinstance(v,float) else v for k,v in row.items()} for row in rows)
    print(json.dumps(dict(rows=18,original_common_radius=radius,standardized_critical_value=critical,
        maximum_absolute_error=maximum_error,interval_scope=SCOPE),sort_keys=True))

if __name__=="__main__":
    main()
