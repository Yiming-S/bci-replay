"""Verify the source and budget effects and interval estimates from aggregate arm means.

Run from the extracted package with Python 3 and NumPy 1.22 or newer. No
training data, participant-level outcomes or model checkpoints are required.
"""
from pathlib import Path
import argparse
import csv
import json
import math
import numpy as np

ROOT = Path(__file__).resolve().parents[3] / 'data/followup/replay_extension'
# Each experiment and dataset uses its own paired-repeat draw matrix.
SEEDS = {
    'identity': {'Stieger2021': 85230132971967532456044292955708787208,
                 'SHU_MI': 230771633474754555364500246376423717681},
    'budget': {'Stieger2021': 68464864485443638561986789593310223637},
}
DIRECT = 'EEGNet_minus_REVE'
MODELS = ('REVE', 'EEGNet')
METRICS = ('bacc', 'logprob')
LEVELS = ('balanced_accuracy_percent', 'mean_true_class_log_probability_nats')
SCOPE = 'conditional_fixed_archive_users_stages_and_starting_model_family'
REPEATS = 20
DRAWS = 10_000
TOL = 1e-10


def require(condition, context):
    if not condition:
        raise ValueError(context)


def read_rows(path, keys):
    rows = {}
    with path.open(encoding='utf-8', newline='') as stream:
        for row in csv.DictReader(stream):
            key = tuple(row[field] for field in keys)
            require(key not in rows and None not in row and None not in row.values(), (path, key))
            rows[key] = row
    return rows


def contrasts(experiment, means):
    # Vectorized across balanced accuracy, log probability and all 20 repeats.
    effects = {}
    if experiment == 'identity':
        # A and B select two other users. C and D select one own record and
        # one other user's record. A and C use random sampling, B and D ranking.
        a, b, c, d = (means[k] for k in 'ABCD')
        effects['ranking_others'] = b - a
        effects['ranking_mixed'] = d - c
        effects['composition_random'] = c - a
        effects['composition_score'] = d - b
        effects['ranking_by_source'] = effects['composition_score'] - effects['composition_random']
    else:
        # S, M, L are the three evaluation checkpoints on each training path.
        for step in 'SML':
            new = means['FT48_' + step] - means['FT32_' + step]
            effects['dose_' + step] = new
            for count in ('32', '48'):
                arm = count + '_' + step
                effects['history' + arm] = means['Uniform' + arm] - means['FT' + arm]
            effects['interaction_' + step] = means['Uniform48_' + step] - means['Uniform32_' + step] - new
            if step != 'S':
                for prefix in ('dose_', 'interaction_'):
                    effects[prefix + step + '_minus_S'] = effects[prefix + step] - effects[prefix + 'S']
    return effects


def verify(folder, experiment):
    data = folder / experiment
    key = ('dataset', 'learner', 'arm')
    repeats = read_rows(data / 'arm_repeats.csv', key + ('repeat_index',))
    levels = read_rows(data / 'arm_means.csv', key)
    saved = read_rows(data / 'contrasts.csv', ('dataset', 'learner', 'contrast', 'metric'))
    arms = ('A', 'B', 'C', 'D') if experiment == 'identity' else tuple(
        f'{arm}_{step}' for step in 'SML' for arm in ('FT32', 'FT48', 'Uniform32', 'Uniform48'))
    family = {'identity': 30, 'budget': 48}[experiment]
    errors = []
    primary = []
    records = []
    absolute_max, scaled_max = np.zeros((2, DRAWS))
    n_rows = len(repeats)

    def compare(value, row, name):
        error = abs(float(row[name]) - float(value))
        require(math.isfinite(error) and error <= TOL, (name, value, row))
        errors.append(error)

    for dataset, seed in SEEDS[experiment].items():
        n_users, stages = ((20, '2,3,4,5,6') if experiment == 'budget' else
                           (42, '3,4,5,6') if dataset == 'Stieger2021' else (25, '3,4'))
        vectors = {}
        for model in MODELS:
            means = {}
            for arm in arms:
                index = (dataset, model, arm)
                series = [repeats.pop(index + (str(i),)) for i in range(REPEATS)]
                v = np.asarray([[float(r[field]) for field in LEVELS] for r in series])
                require(np.isfinite(v).all() and np.all((v[:, 0] >= 0) & (v[:, 0] <= 100))
                        and np.all(v[:, 1] <= 0), index)
                level = levels.pop(index)
                for field, y in zip(LEVELS, v.mean(axis=0)):
                    compare(y, level, field)
                means[arm] = v
            vectors[model] = contrasts(experiment, means)
        vectors[DIRECT] = {k: vectors['EEGNet'][k] - v for k, v in vectors['REVE'].items()}
        # Multiply by bootstrap multiplicities to preserve the same pairing for
        # every endpoint in a dataset, including direct decoder differences.
        rng = np.random.Generator(np.random.PCG64(seed))
        indices = rng.integers(0, REPEATS, size=(DRAWS, REPEATS), dtype=np.int64)
        freq = np.zeros((DRAWS, REPEATS), dtype=float)
        np.add.at(freq, (np.arange(DRAWS)[:, None], indices), 1. / REPEATS)
        for model, effects in vectors.items():
            for effect, mat in effects.items():
                for k, metric in enumerate(METRICS):
                    index = (dataset, model, effect, metric)
                    row = saved.pop(index)
                    is_ba = metric == 'bacc'
                    require(row['primary'] == str(is_ba) and row['interval_scope'] == SCOPE
                            and row['role'] == ('model_difference' if model == DIRECT else 'component')
                            and row['unit'] == ('percentage_points' if is_ba else 'nats')
                            and int(row['repetitions']) == REPEATS
                            and int(row['users']) == n_users and row['stages'] == stages, index)
                    v = mat[:, k]
                    mean, sd = v.mean(), v.std(ddof=1)
                    se = sd / math.sqrt(REPEATS)
                    draws = np.sum(freq * v, axis=1)
                    lo, hi = np.quantile(draws, [0.025, 0.975], method='linear')
                    vals = dict(estimate=mean, repeat_sd=sd, repeat_mc_se=se,
                                pointwise95_lo=lo, pointwise95_hi=hi)
                    for field, y in vals.items():
                        compare(y, row, field)
                    records.append(index)
                    if is_ba:
                        require(se > 0, index)
                        delta = np.abs(draws - mean)
                        np.maximum(absolute_max, delta, out=absolute_max)
                        np.maximum(scaled_max, delta / se, out=scaled_max)
                        primary.append((row, mean, se))
                    else:
                        require(all(row[b + '_lo'] == row[b + '_hi'] == ''
                                    for b in ('common95', 'standardized95')), index)
    require(not saved and not repeats and not levels and len(records) == 2 * family
            and len(primary) == family, 'Incomplete or extra rows in ' + experiment)
    radius = np.quantile(absolute_max, 0.95, method='linear')
    critical = np.quantile(scaled_max, 0.95, method='linear')
    counts = {'common95': 0, 'standardized95': 0}
    for row, mean, se in primary:
        for band, half in [('common95', radius), ('standardized95', critical * se)]:
            compare(mean - half, row, band + '_lo')
            compare(mean + half, row, band + '_hi')
            counts[band] += int(abs(mean) > half)
    return dict(arm_repeats=n_rows, balanced_accuracy=family, log_probability=family,
                common_radius=float(radius), fixed_se_critical_value=float(critical),
                intervals_excluding_zero=counts, largest_absolute_error=max(errors))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--summaries-root', type=Path, default=ROOT)
    args = parser.parse_args()
    print(json.dumps({name: verify(args.summaries_root, name) for name in SEEDS}, indent=2))
