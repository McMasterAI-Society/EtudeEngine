"""Fill in difficulty for every catalog piece without a true PSyllabus level."""
from __future__ import annotations

from research.src.assessment.difficulty.catalog.catalog import PieceCatalog
from research.src.assessment.difficulty.model.calibration import LEVEL_MAX, LEVEL_MIN, LevelCalibrator
from research.src.assessment.difficulty.model.ranker import DifficultyRanker
from research.src.assessment.difficulty.schema import DifficultyEstimate


def estimate_missing_difficulties(catalog: PieceCatalog, ranker: DifficultyRanker,
                                  calibrator: LevelCalibrator | None, features_by_score: dict) -> int:
    """Set a model estimate on every piece without a difficulty yet.

    features_by_score: {score_id: ranker input}; for PSyllabusModelRanker the score MIDI path.
    calibrator: None for now, the ranker's 0–10 level is used as is (calibration comes later).
    Returns how many pieces were filled: after matching, that should equal the pieces without
    a PSyllabus level; fewer means some had no entry in features_by_score.
    """
    if calibrator is not None:
        # TODO: raw scores for catalog.anchors() → calibrator.fit(raw, true levels),
        #       then level = calibrator.level(raw) below.
        raise NotImplementedError("calibration is not implemented yet; pass calibrator=None")
    filled = 0
    for piece in catalog.pieces():
        if piece.difficulty is not None or piece.score_id not in features_by_score:
            continue
        level = min(max(ranker.score(features_by_score[piece.score_id]), LEVEL_MIN), LEVEL_MAX)
        catalog.set_difficulty(piece.score_id, DifficultyEstimate(level, source="model", uncertainty=1.0))
        filled += 1
    return filled
