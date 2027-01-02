"""Anchored skill: piece difficulty adjusted by how well it was played (Rasch form)."""
from __future__ import annotations

import math

from research.src.assessment.anchoring.schema import SkillEstimate

Q_CLIP = (0.02, 0.98)      # avoid infinite logits at q = 0 or 1
LEVEL_RANGE = (0.0, 10.0)  # same scale as PSyllabus piece difficulty (0–10)


def anchored_skill(performance_id: str, difficulty: float, quality: float, *,
                   scale: float = 1.0, band: float = 1.0) -> SkillEstimate:
    """Skill on the 0–10 scale: theta = d + scale * log(q / (1 - q)), clipped to [0, 10].

    q = 0.5 means 'playing at the piece's level'; scale converts quality logits into
    difficulty levels (to tune on MAJEPPA labels).
    """
    q = min(max(quality, Q_CLIP[0]), Q_CLIP[1])
    theta = _clip_level(difficulty + scale * math.log(q / (1 - q)))
    return SkillEstimate(performance_id, theta, (_clip_level(theta - band), _clip_level(theta + band)),
                         difficulty, quality, details={"logit_q": math.log(q / (1 - q)), "scale": scale})


def _clip_level(level: float) -> float:
    return min(max(level, LEVEL_RANGE[0]), LEVEL_RANGE[1])
