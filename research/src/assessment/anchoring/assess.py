"""Assess one performance: features → quality among MAJEPPA peers → skill anchored on the piece."""
from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

from research.src.assessment.anchoring.anchor import anchored_skill
from research.src.assessment.anchoring.quality import MIN_PEERS, performance_quality
from research.src.assessment.anchoring.schema import SkillEstimate
from research.src.assessment.common.midi import MidiFile, read_midi
from research.src.assessment.difficulty.catalog.catalog import PieceCatalog
from research.src.assessment.difficulty.model.ranker import DifficultyRanker
from research.src.assessment.performance import config as cfg
from research.src.assessment.performance.cli.extract_features import analyze_one
from research.src.assessment.performance.ingest import Pair


@dataclass
class UserPair(Pair):
    """A Pair built from explicit file paths instead of the MAJEPPA folder layout."""
    performance_path: Path | None = None
    score_path: Path | None = None
    alignment_path: Path | None = None

    @cached_property
    def performance(self) -> MidiFile:
        return read_midi(self.performance_path)

    @cached_property
    def score(self) -> MidiFile:
        return read_midi(self.score_path)

    @property
    def alignment_folder(self) -> Path:
        return self.alignment_path


def assess_performance(performance_midi: Path, score_midi: Path, alignment_folder: Path, *,
                       catalog: PieceCatalog, reference_rows: list[dict], score_id: str | None = None,
                       ranker: DifficultyRanker | None = None, performance_id: str = "user",
                       scale: float = 1.0) -> SkillEstimate:
    """Skill on the 0–10 scale for one performance of one piece.

    alignment_folder: the aligner's output for this pair (decision.json, baseline_alignment.csv,
    final_alignment.csv). reference_rows: performance_features.csv rows of MAJEPPA performances,
    the peers q is measured against (the same piece if it has >= MIN_PEERS of them, else all).
    score_id: the MAJEPPA score, if the piece is one; its catalog difficulty is used, otherwise
    ranker.score(score_midi), e.g. PSyllabusModelRanker.
    Raises ValueError when there is no difficulty or no usable feature.
    """
    record = {"score_id": score_id or Path(score_midi).stem, "performance_id": performance_id}
    pair = UserPair(record, midi_dir=Path(performance_midi).parent,     # midi_dir set → dynamics runs
                    performance_path=Path(performance_midi), score_path=Path(score_midi),
                    alignment_path=Path(alignment_folder))
    row = analyze_one(pair)[0]

    try:
        estimate = catalog.get_difficulty(score_id) if score_id else None
    except KeyError:
        estimate = None
    if estimate is not None:
        difficulty, source = estimate.level, estimate.source
    elif ranker is not None:
        difficulty, source = ranker.score(Path(score_midi)), "model"
    else:
        raise ValueError(f"no difficulty for {score_id or score_midi}: not in the catalog and no ranker")

    others = [r for r in reference_rows if r["performance_id"] != performance_id]
    same_piece = [r for r in others if score_id and r["score_id"] == score_id]
    peers = same_piece if len(same_piece) >= MIN_PEERS else others
    quality = performance_quality(row, peers)
    if quality is None:
        raise ValueError("no usable feature for this performance (all blank)")

    skill = anchored_skill(performance_id, difficulty, quality, scale=scale)
    skill.details.update(difficulty_source=source, peers=len(peers),
                         peer_scope="piece" if peers is same_piece else "all",
                         features={name: row[name] for name in cfg.FEATURES})
    return skill
