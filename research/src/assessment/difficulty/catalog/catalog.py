"""The piece catalog: every MAJEPPA score with its difficulty, behind one interface.

File-backed for now (CSV); a web service can wrap the same methods later.
"""
from __future__ import annotations

from pathlib import Path

from research.src.assessment.common.io import read_csv, write_csv
from research.src.assessment.difficulty.catalog.matching import Match
from research.src.assessment.difficulty.schema import DifficultyEstimate, Piece

DEFAULT_PATH = Path("results/catalog.csv")
HEADERS = ["score_id", "composer", "title", "psyllabus_key", "level", "source", "uncertainty"]


class PieceCatalog:
    """Look up pieces and their difficulty by MAJEPPA score_id."""

    def __init__(self, pieces: list[Piece]):
        self._pieces = {p.score_id: p for p in pieces}

    # --- building ---------------------------------------------------------------
    @classmethod
    def from_majeppa(cls, metadata_csv: Path = Path("data/majeppa/metadata.csv")) -> PieceCatalog:
        """One Piece per distinct score_id (composer + piece_title from metadata), unmatched."""
        rows, _ = read_csv(metadata_csv)
        pieces: dict[str, Piece] = {}
        for row in rows:
            score_id = row["score_id"].strip()
            if score_id and score_id not in pieces:      # performances without a score are skipped
                pieces[score_id] = Piece(score_id, row["composer"].strip(), row["piece_title"].strip())
        return cls(list(pieces.values()))

    def apply_matches(self, matches: list[Match]) -> int:
        """Attach PSyllabus levels as true-label difficulties; returns how many matched.

        Unmatched pieces keep difficulty=None; the model fills those (model/estimate.py).
        """
        applied = 0
        for m in matches:
            piece = self._pieces.get(m.score_id)
            if piece is None:
                continue
            piece.psyllabus_key = m.psyllabus_key
            piece.difficulty = DifficultyEstimate(float(m.level), source="psyllabus", uncertainty=0.0)
            applied += 1
        return applied

    # --- serving ------------------------------------------------------------------
    def pieces(self) -> list[Piece]:
        return list(self._pieces.values())

    def get(self, score_id: str) -> Piece:
        return self._pieces[score_id]

    def get_difficulty(self, score_id: str) -> DifficultyEstimate | None:
        return self._pieces[score_id].difficulty

    def set_difficulty(self, score_id: str, estimate: DifficultyEstimate) -> None:
        self._pieces[score_id].difficulty = estimate

    def anchors(self) -> list[Piece]:
        """Pieces with a true PSyllabus level (used to calibrate the model)."""
        return [p for p in self._pieces.values()
                if p.difficulty is not None and p.difficulty.source == "psyllabus"]

    # --- persistence --------------------------------------------------------------
    def save(self, path: Path = DEFAULT_PATH) -> None:
        """Write score_id, composer, title, psyllabus_key, level, source, uncertainty (None → blank)."""
        rows = []
        for p in self._pieces.values():
            d = p.difficulty
            rows.append({"score_id": p.score_id, "composer": p.composer, "title": p.title,
                         "psyllabus_key": p.psyllabus_key or "",
                         "level": "" if d is None else d.level,
                         "source": "" if d is None else d.source,
                         "uncertainty": "" if d is None or d.uncertainty is None else d.uncertainty})
        write_csv(Path(path), rows, HEADERS)

    @classmethod
    def load(cls, path: Path = DEFAULT_PATH) -> PieceCatalog:
        """Read a catalog written by save(); blank level → no difficulty."""
        rows, _ = read_csv(path)
        pieces = []
        for row in rows:
            difficulty = None
            if row["level"]:
                difficulty = DifficultyEstimate(float(row["level"]), row["source"],
                                                float(row["uncertainty"]) if row["uncertainty"] else None)
            pieces.append(Piece(row["score_id"], row["composer"], row["title"],
                                row["psyllabus_key"] or None, difficulty))
        return cls(pieces)
