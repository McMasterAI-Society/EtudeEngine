"""How close predicted difficulty levels are to true ones: pure functions, no file I/O.

Every function takes two equal-length sequences, true levels and predicted levels (0–10;
predictions may be fractional, e.g. the 5-checkpoint mean moves in steps of 0.2).
"""
from __future__ import annotations

import math
import random
from collections.abc import Callable, Sequence

import numpy as np

LEVELS = range(11)   # PSyllabus 0..10
_EPS = 1e-9          # so that 6.0 - 5.0 counts as "within 1" despite float rounding


def _check(true: Sequence[float], pred: Sequence[float]) -> None:
    if len(true) != len(pred) or not true:
        raise ValueError(f"need two non-empty sequences of equal length, got {len(true)}, {len(pred)}")


def round_level(x: float) -> int:
    """Nearest whole level, halves rounded up (5.5 → 6), not to even like round()."""
    return math.floor(x + 0.5)


# --- distance -----------------------------------------------------------------------------
def errors(true: Sequence[float], pred: Sequence[float]) -> list[float]:
    """Signed error per piece, pred − true: positive = the model rates it harder."""
    _check(true, pred)
    return [p - t for t, p in zip(true, pred)]


def mae(true: Sequence[float], pred: Sequence[float]) -> float:
    """Mean absolute error in levels."""
    return sum(abs(e) for e in errors(true, pred)) / len(true)


def rmse(true: Sequence[float], pred: Sequence[float]) -> float:
    """Root mean squared error in levels (punishes large misses more than MAE)."""
    return math.sqrt(sum(e * e for e in errors(true, pred)) / len(true))


def bias(true: Sequence[float], pred: Sequence[float]) -> float:
    """Mean signed error: > 0 means the model overrates difficulty on average."""
    return sum(errors(true, pred)) / len(true)


def within(true: Sequence[float], pred: Sequence[float], k: float) -> float:
    """Share of pieces with |pred − true| <= k levels."""
    return sum(abs(e) <= k + _EPS for e in errors(true, pred)) / len(true)


def exact(true: Sequence[float], pred: Sequence[float]) -> float:
    """Share of pieces whose prediction, rounded to a whole level, equals the true level."""
    _check(true, pred)
    return sum(round_level(p) == t for t, p in zip(true, pred)) / len(true)


# --- order --------------------------------------------------------------------------------
def kendall_tau_c(x: Sequence[float], y: Sequence[float]) -> float:
    """Stuart's tau-c: rank agreement in [-1, 1] that allows for ties.

    (concordant − discordant pairs) / (n² (m − 1) / (2m)), with m the smaller number of
    distinct values in x or y. Pairs tied in either sequence count as neither. Returns nan
    when either sequence is constant.
    """
    _check(x, y)
    n = len(x)
    m = min(len(set(x)), len(set(y)))
    if m < 2:
        return math.nan
    xa, ya = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    agreement = np.sign(xa[:, None] - xa[None, :]) * np.sign(ya[:, None] - ya[None, :])
    score = agreement.sum() / 2            # every unordered pair appears twice
    return float(2 * m * score / (n * n * (m - 1)))


def _average_ranks(values: Sequence[float]) -> list[float]:
    """1-based ranks; tied values share the mean of their positions."""
    order = sorted(range(len(values)), key=lambda i: values[i])
    ranks = [0.0] * len(values)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return ranks


def spearman(x: Sequence[float], y: Sequence[float]) -> float:
    """Spearman rank correlation (Pearson on average ranks); nan when either is constant."""
    _check(x, y)
    rx, ry = _average_ranks(x), _average_ranks(y)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    cov = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    vx, vy = sum((a - mx) ** 2 for a in rx), sum((b - my) ** 2 for b in ry)
    return cov / math.sqrt(vx * vy) if vx and vy else math.nan


# --- tables -------------------------------------------------------------------------------
def confusion_matrix(true: Sequence[int], pred: Sequence[float]) -> list[list[int]]:
    """11×11 counts: row = true level, column = prediction rounded to a level."""
    _check(true, pred)
    table = [[0] * len(LEVELS) for _ in LEVELS]
    for t, p in zip(true, pred):
        table[int(t)][min(max(round_level(p), LEVELS[0]), LEVELS[-1])] += 1
    return table


def per_level(true: Sequence[int], pred: Sequence[float]) -> dict[int, dict[str, float]]:
    """{true level: n, mae, bias, within_1} for each level present in true."""
    _check(true, pred)
    out = {}
    for level in sorted(set(true)):
        t = [x for x in true if x == level]
        p = [q for x, q in zip(true, pred) if x == level]
        out[int(level)] = {"n": len(t), "mae": mae(t, p), "bias": bias(t, p),
                           "within_1": within(t, p, 1)}
    return out


# --- uncertainty --------------------------------------------------------------------------
Metric = Callable[[Sequence[float], Sequence[float]], float]


def bootstrap_ci(metric: Metric, true: Sequence[float], pred: Sequence[float], *,
                 n_resamples: int = 2000, level: float = 0.95,
                 seed: int = 0) -> tuple[float, float]:
    """Percentile bootstrap interval for metric(true, pred), resampling pieces with replacement."""
    _check(true, pred)
    rng = random.Random(seed)
    n = len(true)
    values = []
    for _ in range(n_resamples):
        idx = [rng.randrange(n) for _ in range(n)]
        value = metric([true[i] for i in idx], [pred[i] for i in idx])
        if not math.isnan(value):
            values.append(value)
    if not values:
        return math.nan, math.nan
    values.sort()
    tail = (1 - level) / 2
    lo = values[int(tail * (len(values) - 1))]
    hi = values[int(round((1 - tail) * (len(values) - 1)))]
    return lo, hi


# --- everything at once -------------------------------------------------------------------
METRICS: dict[str, Metric] = {
    "mae": mae,
    "rmse": rmse,
    "bias": bias,
    "exact": exact,
    "within_1": lambda t, p: within(t, p, 1),
    "within_2": lambda t, p: within(t, p, 2),
    "kendall_tau_c": kendall_tau_c,
    "spearman": spearman,
}


def summarize(true: Sequence[float], pred: Sequence[float], *, ci: bool = True,
              n_resamples: int = 2000, seed: int = 0) -> dict[str, dict[str, float]]:
    """{metric: {value, ci_low, ci_high}} for every metric in METRICS (no ci keys if ci=False)."""
    out = {}
    for name, metric in METRICS.items():
        entry = {"value": metric(true, pred)}
        if ci:
            entry["ci_low"], entry["ci_high"] = bootstrap_ci(metric, true, pred,
                                                             n_resamples=n_resamples, seed=seed)
        out[name] = entry
    return out
