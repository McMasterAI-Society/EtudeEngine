"""End-to-end anchoring demo: catalog → piece difficulty → performance quality → anchored skill.

PYTHONPATH=src uv run python -m src.scripts.anchor_demo [--features CSV] [--rebuild-catalog]
Needs data/majeppa, data/psyllabus, models/psyllabus (the download scripts) and the features CSV
from assessment.performance.cli.extract_features. The catalog (~3.5 min of model inference on
CPU) is built once into results/catalog.csv and loaded on later runs.
"""
import argparse
from collections import defaultdict
from pathlib import Path
from statistics import fmean, median

from research.src.assessment.anchoring.anchor import anchored_skill
from research.src.assessment.anchoring.quality import MIN_PEERS, performance_qualities
from research.src.assessment.common.io import read_csv, write_csv
from research.src.assessment.difficulty.catalog.catalog import DEFAULT_PATH as CATALOG_CSV, PieceCatalog
from research.src.assessment.difficulty.catalog.matching import match_pieces
from research.src.assessment.difficulty.catalog.psyllabus import load_psyllabus
from research.src.assessment.difficulty.model.estimate import estimate_missing_difficulties
from research.src.assessment.difficulty.model.ranker import CHECKPOINT_DIR

DATA = Path("data")
FEATURES_CSV = Path("feature_output/performance_features.csv")   # from assessment.performance.cli.extract_features
SKILLS_CSV = Path("results/skills.csv")
GROUP_ORDER = ("beginner", "intermediate", "advanced")            # values of performance.config.LEVEL_GROUP
SKILL_HEADERS = ["performance_id", "score_id", "expertise_level", "proficiency_group",
                 "difficulty", "difficulty_source", "quality", "theta", "band_low", "band_high"]


def build_catalog(checkpoint_dir: Path) -> PieceCatalog:
    """Steps 1–2: MAJEPPA pieces, PSyllabus levels where matched, the model's level elsewhere."""
    from research.src.assessment.difficulty.model.ranker import PSyllabusModelRanker    # imports torch

    catalog = PieceCatalog.from_majeppa(DATA / "majeppa/metadata.csv")
    matches = match_pieces(catalog.pieces(), load_psyllabus(DATA / "psyllabus/new_clean_data.json"))
    matched = catalog.apply_matches(matches)
    print(f"matched {matched}/{len(catalog.pieces())} pieces to PSyllabus")
    midi = {p.score_id: DATA / f"majeppa/score/{p.score_id}.mid" for p in catalog.pieces()}
    midi = {score_id: path for score_id, path in midi.items() if path.exists()}
    filled = estimate_missing_difficulties(catalog, PSyllabusModelRanker(checkpoint_dir), None, midi)
    left = sum(p.difficulty is None for p in catalog.pieces())
    print(f"model difficulty for {filled} more pieces; {left} without difficulty")
    return catalog


def qualities(rows: list[dict]) -> list[float | None]:
    """q per row: among the same piece's performances, or all of them for pieces with < MIN_PEERS."""
    by_piece = defaultdict(list)
    for i, row in enumerate(rows):
        by_piece[row["score_id"]].append(i)
    q = performance_qualities(rows)
    for indices in by_piece.values():
        if len(indices) >= MIN_PEERS:
            for i, value in zip(indices, performance_qualities([rows[i] for i in indices])):
                q[i] = value
    return q


def spearman(x: list[float], y: list[float]) -> float:
    """Rank correlation (average ranks for ties)."""
    def ranks(values):
        order = sorted(range(len(values)), key=values.__getitem__)
        result = [0.0] * len(values)
        i = 0
        while i < len(order):
            j = i
            while j + 1 < len(order) and values[order[j + 1]] == values[order[i]]:
                j += 1
            for k in range(i, j + 1):
                result[order[k]] = (i + j) / 2
            i = j + 1
        return result
    rx, ry = ranks(x), ranks(y)
    mx, my = fmean(rx), fmean(ry)
    cov = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    sx = sum((a - mx) ** 2 for a in rx) ** 0.5
    sy = sum((b - my) ** 2 for b in ry) ** 0.5
    return cov / (sx * sy) if sx and sy else float("nan")


def main() -> None:
    p = argparse.ArgumentParser(description="Anchored skill per performance on the 0–10 difficulty scale.")
    p.add_argument("--features", type=Path, default=FEATURES_CSV)
    p.add_argument("--catalog", type=Path, default=CATALOG_CSV)
    p.add_argument("--rebuild-catalog", action="store_true", help="rebuild even if --catalog exists")
    p.add_argument("--checkpoints", type=Path, default=CHECKPOINT_DIR)
    p.add_argument("--scale", type=float, default=1.0, help="levels per quality logit")
    p.add_argument("--out", type=Path, default=SKILLS_CSV)
    args = p.parse_args()

    # 1–2. Catalog: piece difficulty for every MAJEPPA score
    if args.catalog.exists() and not args.rebuild_catalog:
        catalog = PieceCatalog.load(args.catalog)
        print(f"loaded {args.catalog}")
    else:
        catalog = build_catalog(args.checkpoints)
        catalog.save(args.catalog)
        print(f"saved {args.catalog}")

    # 3. Quality per performance, then anchored skill
    rows, _ = read_csv(args.features)
    known = {piece.score_id for piece in catalog.pieces()}
    skills, skipped = [], 0
    for row, q in zip(rows, qualities(rows)):
        d = catalog.get_difficulty(row["score_id"]) if row["score_id"] in known else None
        if d is None or q is None:
            skipped += 1
            continue
        s = anchored_skill(row["performance_id"], d.level, q, scale=args.scale)
        skills.append({"performance_id": s.performance_id, "score_id": row["score_id"],
                       "expertise_level": row["expertise_level"],
                       "proficiency_group": row["proficiency_group"],
                       "difficulty": s.difficulty, "difficulty_source": d.source, "quality": s.quality,
                       "theta": s.theta, "band_low": s.level_band[0], "band_high": s.level_band[1]})
    write_csv(args.out, skills, SKILL_HEADERS)
    print(f"skill for {len(skills)} of {len(rows)} performances ({skipped} without difficulty or "
          f"quality) -> {args.out}")

    # 4. Result: does theta separate beginner / intermediate / advanced?
    by_group = defaultdict(list)
    for s in skills:
        by_group[s["proficiency_group"]].append(s)
    print(f"\n{'group':14} {'n':>5} {'median d':>9} {'median q':>9} {'median theta':>13}")
    for group in [*GROUP_ORDER, *sorted(set(by_group) - set(GROUP_ORDER))]:
        g = by_group.get(group, [])
        if g:
            print(f"{group:14} {len(g):5d} {median(s['difficulty'] for s in g):9.2f} "
                  f"{median(s['quality'] for s in g):9.2f} {median(s['theta'] for s in g):13.2f}")
    ordered = [s for s in skills if s["proficiency_group"] in GROUP_ORDER]
    if ordered:
        group_rank = [GROUP_ORDER.index(s["proficiency_group"]) for s in ordered]
        print("\nrank correlation with group order (beginner < intermediate < advanced):")
        for name in ("difficulty", "quality", "theta"):
            print(f"  {name:10} {spearman(group_rank, [s[name] for s in ordered]):+.3f}")


if __name__ == "__main__":
    main()
