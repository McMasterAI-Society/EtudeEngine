"""Turn a performance's feature row into a quality score q in (0, 1)."""
from __future__ import annotations

import bisect
import statistics

from research.src.assessment.common.utils import number

# Direction per feature: +1 = higher is better, -1 = higher is worse.
FEATURE_DIRECTIONS = {
    "missing_note_rate": -1, "extra_note_rate": -1, "possible_wrong_note_rate": -1,
    "timing_irregularity_beats": -1, "tempo_instability_log": -1, "chord_onset_spread_ms": -1,
    "velocity_range_p5_p95": +1, "dynamics_following_rho": +1,
}
MIN_PEERS = 5      # pieces with fewer performances are compared against all performances


def combined_scores(rows: list[dict]) -> list[float | None]:
    """Per row: mean of direction-signed z-scores (vs. these rows) over its non-blank features.

    Higher = better. None when a row has no non-blank feature. A feature that can't be
    compared (only one row has it, or it doesn't vary) counts as z = 0.
    """
    stats = {}
    for feature, sign in FEATURE_DIRECTIONS.items():
        values = [v for r in rows if (v := number(r.get(feature))) is not None]
        if values:
            sd = statistics.pstdev(values)
            stats[feature] = (statistics.fmean(values), sd, sign)
    combined = []
    for r in rows:
        zs = [sign * (v - mean) / sd if sd > 0 else 0.0 for feature, (mean, sd, sign) in stats.items()
              if (v := number(r.get(feature))) is not None]
        combined.append(statistics.fmean(zs) if zs else None)
    return combined


def performance_qualities(rows: list[dict]) -> list[float | None]:
    """q for every row: its percentile among the rows (mid-rank, so ties share and 0 < q < 1).

    One row alone gets 0.5. None where combined_scores is None.
    """
    combined = combined_scores(rows)
    valid = sorted(c for c in combined if c is not None)
    qualities = []
    for c in combined:
        if c is None:
            qualities.append(None)
            continue
        below = bisect.bisect_left(valid, c)
        equal = bisect.bisect_right(valid, c) - below
        qualities.append((below + 0.5 * equal) / len(valid))
    return qualities


def performance_quality(row: dict, peers: list[dict]) -> float | None:
    """q for one row of performance_features.csv among peers (blank features are skipped).

    peers: performances to compare against, e.g. the same piece, or all performances when the
    piece has fewer than MIN_PEERS; row is added if it isn't in peers. q = 0.5 means the median
    of the peers. Returns None when the row has no usable feature.
    """
    rows = peers if any(p is row for p in peers) else [*peers, row]
    index = next(i for i, p in enumerate(rows) if p is row)
    return performance_qualities(rows)[index]
