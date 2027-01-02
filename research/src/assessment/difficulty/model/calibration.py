"""Map raw ranker scores onto the 0–10 level scale using the matched (anchor) pieces."""
from __future__ import annotations

LEVEL_MIN, LEVEL_MAX = 0, 10


class LevelCalibrator:
    """Monotonic score → level mapping: interpolation between known anchors."""

    def fit(self, raw_scores: list[float], levels: list[int]) -> LevelCalibrator:
        """Learn the mapping from anchor pieces (raw score, true PSyllabus level)."""
        # TODO: sklearn.isotonic.IsotonicRegression(y_min=LEVEL_MIN, y_max=LEVEL_MAX, out_of_bounds="clip")
        #       fallback if too few anchors: map score ranks onto PSyllabus's level distribution.
        raise NotImplementedError

    def level(self, raw_score: float) -> float:
        """Calibrated level in [0, 10]."""
        raise NotImplementedError
