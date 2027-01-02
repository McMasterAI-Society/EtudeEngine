"""Skill on the 0–10 scale for one user's performance of one piece.

PYTHONPATH=src uv run python -m src.scripts.assess_user PERFORMANCE.mid SCORE.mid ALIGNMENT_FOLDER [--score-id S_XXXX]
ALIGNMENT_FOLDER: the aligner's output for this pair. Needs results/catalog.csv (built by
anchor_demo) and the MAJEPPA performance_features.csv as peers. Without --score-id, or for a
score not in the catalog, the piece's difficulty comes from the PSyllabus model.
"""
import argparse
from pathlib import Path

from research.src.assessment.anchoring.assess import assess_performance
from research.src.assessment.common.io import read_csv
from research.src.assessment.difficulty.catalog.catalog import DEFAULT_PATH as CATALOG_CSV, PieceCatalog
from research.src.assessment.difficulty.model.ranker import CHECKPOINT_DIR

FEATURES_CSV = Path("feature_output/performance_features.csv")


def main() -> None:
    p = argparse.ArgumentParser(description="Skill on the 0–10 scale for one performance.")
    p.add_argument("performance_midi", type=Path)
    p.add_argument("score_midi", type=Path)
    p.add_argument("alignment_folder", type=Path)
    p.add_argument("--score-id", help="MAJEPPA score_id, if the piece is in MAJEPPA")
    p.add_argument("--performance-id", default="user")
    p.add_argument("--features", type=Path, default=FEATURES_CSV, help="MAJEPPA peers")
    p.add_argument("--catalog", type=Path, default=CATALOG_CSV)
    p.add_argument("--checkpoints", type=Path, default=CHECKPOINT_DIR)
    p.add_argument("--scale", type=float, default=1.0)
    args = p.parse_args()

    catalog = PieceCatalog.load(args.catalog)
    known = {piece.score_id for piece in catalog.pieces()}
    ranker = None
    if args.score_id not in known or catalog.get_difficulty(args.score_id) is None:
        from research.src.assessment.difficulty.model.ranker import PSyllabusModelRanker     # imports torch
        ranker = PSyllabusModelRanker(args.checkpoints)
    reference_rows, _ = read_csv(args.features)

    skill = assess_performance(args.performance_midi, args.score_midi, args.alignment_folder,
                               catalog=catalog, reference_rows=reference_rows, score_id=args.score_id,
                               ranker=ranker, performance_id=args.performance_id, scale=args.scale)
    d = skill.details
    print(f"piece difficulty  {skill.difficulty:.1f}  ({d['difficulty_source']})")
    print(f"quality q         {skill.quality:.2f}  (among {d['peers']} MAJEPPA performances, scope: {d['peer_scope']})")
    print(f"skill theta       {skill.theta:.2f}  (band {skill.level_band[0]:.2f}–{skill.level_band[1]:.2f}, 0–10 scale)")
    print("features:", {k: v for k, v in d["features"].items() if v != ""})


if __name__ == "__main__":
    main()
