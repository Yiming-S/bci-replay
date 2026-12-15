"""Recompute the four-field identity score's ROC AUC and average precision.

Stieger2021 confirmation cohort, exploratory analysis.
Each CSV row groups all pairs tied at one score, in descending score order.
The positive class consists of recordings from the same user. The counts
retain the ranking and ties needed for these two point estimates. The
query-user bootstrap interval additionally requires user-level information.
Run with Python 3 and the data/identity_score_counts.csv file.
"""
import csv
from fractions import Fraction
from pathlib import Path


def read_counts(path):
    with path.open(newline="", encoding="utf-8") as stream:
        rows = csv.reader(stream)
        if next(rows, None) != ["rank_desc", "same_user_pairs", "different_user_pairs"]:
            raise ValueError("Unexpected columns")
        counts = []
        for i, row in enumerate(rows, start=1):
            rank, same, other = map(int, row)
            if rank != i or min(same, other) < 0 or same + other == 0:
                raise ValueError(f"Invalid score group {i}")
            counts.append((same, other))
    return counts


def metrics(counts):
    positive = sum(pos for pos, _ in counts)
    negative = sum(neg for _, neg in counts)
    lower_negative = negative
    true_positive = false_positive = 0
    twice_wins = 0
    ap = Fraction(0)
    for pos, neg in counts:
        # An equal score contributes half a win to the ROC AUC.
        lower_negative -= neg
        twice_wins += pos * (2 * lower_negative + neg)
        # Non-interpolated AP uses precision after including the entire tie.
        true_positive += pos
        false_positive += neg
        ap += Fraction(pos, positive) * Fraction(true_positive, true_positive + false_positive)
    return Fraction(twice_wins, 2 * positive * negative), ap


def main():
    counts = read_counts(Path(__file__).resolve().parents[2] / "data/identity_score_counts.csv")
    totals = (len(counts), sum(x for x, _ in counts), sum(y for _, y in counts))
    if totals != (81, 420, 25830):
        raise ValueError("Unexpected score group or pair counts")
    auc, ap = metrics(counts)
    scores = (f"{float(auc):.3f}", f"{float(ap):.3f}")
    print(f"{totals[0]} score groups, {totals[1]} same-user and {totals[2]} different-user pairs")
    print(f"ROC AUC = {float(auc):.12f}, average precision = {float(ap):.12f}")
    if scores != ("0.889", "0.097"):
        raise ValueError("Point estimates differ from the reference at three decimal places")


if __name__ == "__main__":
    main()
