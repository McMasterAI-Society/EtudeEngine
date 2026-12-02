"""Run the PSyllabus model on the MAJEPPA scores that have a true PSyllabus level (issue #1).

PYTHONPATH=src uv run python -m src.scripts.model.predict_anchors [--out CSV] [--limit N]

Test set: MAJEPPA scores matched to a PSyllabus entry (catalog/matching.py, confidence >= 0.8)
whose entry no other score matched (exclusive_matches). Shared entries are mostly whole works
matched by each movement, so their level may not fit any one movement.

Per score it keeps all 5 checkpoint levels and two predictions:
  ensemble  mean of the 5 (what the catalog uses, steps of 0.2)
  held_out  mean of only the checkpoints whose test split held this entry out
            (catalog/psyllabus.py load_held_out_folds); blank when no checkpoint did
The slow step (~1–2 min on CPU); src.scripts.model.evaluate reads its output.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path
from statistics import fmean

from assessment.common.io import write_csv
from assessment.difficulty.catalog.catalog import PieceCatalog
from assessment.difficulty.catalog.matching import Match, exclusive_matches, match_pieces
from assessment.difficulty.catalog.psyllabus import load_held_out_folds, load_psyllabus
from assessment.difficulty.model.ranker import CHECKPOINT_DIR, N_FOLDS

DATA = Path("data")
PREDICTIONS_CSV = Path("results/model_eval/predictions.csv")
FOLD_COLUMNS = [f"fold_{f}" for f in range(N_FOLDS)]
HEADERS = (["score_id", "psyllabus_key", "composer", "title", "true_level", "match_confidence",
            "held_out_folds"] + FOLD_COLUMNS + ["ensemble", "held_out", "error"])


def test_set(data: Path = DATA) -> tuple[PieceCatalog, list[Match], int]:
    """(catalog, exclusive matches sorted by score_id, number of matches before exclusion)."""
    catalog = PieceCatalog.from_majeppa(data / "majeppa/metadata.csv")
    matches = match_pieces(catalog.pieces(), load_psyllabus(data / "psyllabus/new_clean_data.json"))
    return catalog, sorted(exclusive_matches(matches), key=lambda m: m.score_id), len(matches)


def prediction_row(match: Match, piece, levels: list[int] | None, held_out: list[int],
                   error: str = "") -> dict:
    """One CSV row; levels=None when the model failed on this score."""
    row = {"score_id": match.score_id, "psyllabus_key": match.psyllabus_key,
           "composer": piece.composer, "title": piece.title, "true_level": match.level,
           "match_confidence": round(match.confidence, 3),
           "held_out_folds": "|".join(map(str, held_out)), "error": error}
    if levels is not None:
        row.update(zip(FOLD_COLUMNS, levels))
        row["ensemble"] = round(fmean(levels), 2)
        row["held_out"] = round(fmean(levels[f] for f in held_out), 2) if held_out else ""
    return row


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, default=PREDICTIONS_CSV)
    p.add_argument("--checkpoints", type=Path, default=CHECKPOINT_DIR)
    p.add_argument("--limit", type=int, help="only the first N scores (quick check)")
    args = p.parse_args()

    catalog, matches, n_matched = test_set()
    if args.limit:
        matches = matches[:args.limit]
    held_out = load_held_out_folds(DATA / "psyllabus/split_audio.json")
    print(f"{n_matched} matched scores, {len(matches)} with an entry of their own "
          f"({sum(bool(held_out.get(m.psyllabus_key)) for m in matches)} held out by ≥1 checkpoint)")

    from assessment.difficulty.model.ranker import PSyllabusModelRanker    # imports torch
    ranker = PSyllabusModelRanker(args.checkpoints)
    rows, start = [], time.time()
    for i, match in enumerate(matches, 1):
        piece, folds = catalog.get(match.score_id), held_out.get(match.psyllabus_key, [])
        try:
            levels = ranker.fold_levels(DATA / f"majeppa/score/{match.score_id}.mid")
            rows.append(prediction_row(match, piece, levels, folds))
        except Exception as exc:     # one bad MIDI must not stop the run; recorded in "error"
            rows.append(prediction_row(match, piece, None, folds, f"{type(exc).__name__}: {exc}"))
        if i % 50 == 0 or i == len(matches):
            print(f"  {i}/{len(matches)}  ({time.time() - start:.0f}s)")

    write_csv(args.out, rows, HEADERS)
    failed = sum(bool(r["error"]) for r in rows)
    print(f"wrote {args.out}: {len(rows)} rows, {failed} failed")


if __name__ == "__main__":
    main()
