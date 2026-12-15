"""Draw replay controls for a supplied ranked pair.

Each record is a (user ID, session number) tuple. Supply the records that pass
the trial-count requirement and the pair returned by the selector for this
update. The example uses synthetic IDs and needs only the standard library.
"""

from itertools import combinations
from random import Random


def personal_count(pair, user):
    return sum(owner == user for owner, session in pair)


def control_pools(records, ranked, user, stage):
    """Return eligible unordered pairs before and after matching this update."""
    if not isinstance(user, str) or not user.strip() or type(stage) is not int or stage < 3:
        raise ValueError("Supply a user ID and an acquired session of 3 or later")
    records, ranked = list(records), tuple(ranked)
    for record in [*records, *ranked]:
        if not isinstance(record, tuple) or len(record) != 2:
            raise ValueError("Each record must be a (user ID, session) tuple")
        owner, session = record
        if not isinstance(owner, str) or not owner.strip() or type(session) is not int:
            raise ValueError("Each record needs a user ID and an integer session")
        last = stage - 1 if owner == user else stage
        if not 2 <= session <= last:
            raise ValueError(f"Record outside the replay window: {record}")
    if len(set(records)) != len(records):
        raise ValueError("Duplicate records would bias the uniform draw")

    # Each pair occurs exactly once. Sessions from the same owner cannot form a pair.
    all_pairs = [(a, b) for a, b in combinations(sorted(records), 2) if a[0] != b[0]]
    if tuple(sorted(ranked)) not in all_pairs:
        raise ValueError("Ranking must return two eligible records from distinct users")
    k = personal_count(ranked, user)
    matched = [pair for pair in all_pairs if personal_count(pair, user) == k]
    return all_pairs, matched


def draw_controls(records, ranked, user, stage, rng):
    """Sample uniformly from each pool. A draw may coincide with the ranked pair."""
    unrestricted, matched = control_pools(records, ranked, user, stage)
    return rng.choice(unrestricted), rng.choice(matched)


if __name__ == "__main__":
    # A4 is the current session. A5 is held out.
    archive = [("A", 2), ("A", 3)] + [(u, t) for u in "BCD" for t in (2, 3, 4)]
    fs2 = (("A", 3), ("B", 2))
    # Use a fixed example seed for both draws.
    random2, matched2 = draw_controls(archive, fs2, "A", 4, Random(1663))
    for rule, pair in [("FS2", fs2), ("Random2", random2), ("RandomMatched2", matched2)]:
        labels = " + ".join(f"{u}{t}" for u, t in pair)
        print(f"{rule:16} {labels}  personal records = {personal_count(pair, 'A')}")
    assert personal_count(fs2, "A") == personal_count(matched2, "A")

    # Three other users have three sessions each. There are 3 * 3 * 3 pairs
    # with no personal record and 2 * 9 pairs with one personal record.
    for ranked, k, size in [(fs2, 1, 18), ((("C", 3), ("D", 4)), 0, 27)]:
        pool, subset = control_pools(archive, ranked, "A", 4)
        assert len(set(pool)) == len(pool) == 45
        assert len(set(subset)) == len(subset) == size
        assert all(personal_count(pair, "A") == k for pair in subset)
        assert ranked in subset
        print(f"Checked k = {k}: {size} of {len(pool)} pairs eligible for the matched draw")
