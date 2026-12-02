"""Read the PSyllabus labels (new_clean_data.json) into PSyllabusPiece records.

Levels are kept exactly as stored: 0 (easiest) to 10 (hardest), i.e. 11 levels.
Self-test (from the repo root):  PYTHONPATH=src uv run python -m assessment.difficulty.catalog.psyllabus
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

LEVEL_MIN, LEVEL_MAX = 0, 10
DEFAULT_PATH = Path("data/psyllabus/new_clean_data.json")
SPLITS_PATH = Path("data/psyllabus/split_audio.json")   # the model's 5 cross-validation folds


@dataclass
class PSyllabusPiece:
    """One labelled piece. Required fields come first; the rest are optional."""
    key: str                                  # dict key, e.g. "Faure G.Barcarolle 9 - op 101 A minor"
    composer: str                             # "Faure G." (surname + initial)
    title: str                                # PS_title, e.g. "Barcarolle 9 - op 101 A minor"
    level: int                                # ps_rating, 0–10
    syllabus: str | None = None               # source exam board/syllabus, e.g. "AMEB PFL"
    youtube_link: str | None = None
    period: str | None = None                 # e.g. "Romantic"; None when blank or "-"
    duration: float | None = None             # seconds; missing for ~1,075 entries
    related_entries: dict[str, int] = field(default_factory=dict)  # {board: level} from other syllabi


def load_psyllabus(path: Path = DEFAULT_PATH) -> list[PSyllabusPiece]:
    """All pieces with usable composer, title and level; entries missing any of these are dropped."""
    with Path(path).open("r", encoding="utf-8") as handle:
        raw = json.load(handle)

    pieces = []
    for key, entry in raw.items():
        if not isinstance(entry, dict):
            continue
        composer = (entry.get("composer") or "").strip()
        title = (entry.get("PS_title") or "").strip()
        try:
            level = int(str(entry.get("ps_rating", "")).strip())
        except ValueError:
            continue
        if not key or not composer or not title or not LEVEL_MIN <= level <= LEVEL_MAX:
            continue

        related = entry.get("related_entries")
        if isinstance(related, list):                     # 2 entries store a list of records instead
            related = {r.get("syllabus"): r.get("ps") for r in related if isinstance(r, dict)}
        related_levels = {}
        for board, value in (related or {}).items():
            try:
                related_levels[str(board)] = int(value)
            except (TypeError, ValueError):
                pass

        duration = entry.get("duration")
        period = (entry.get("period") or "").strip()
        pieces.append(PSyllabusPiece(
            key=key,
            composer=composer,
            title=title,
            level=level,
            syllabus=(entry.get("syllabus") or "").strip() or None,
            youtube_link=(entry.get("youtube_link") or "").strip() or None,
            period=period if period not in ("", "-") else None,
            duration=float(duration) if isinstance(duration, (int, float)) else None,
            related_entries=related_levels,
        ))
    return pieces


def load_held_out_folds(path: Path = SPLITS_PATH) -> dict[str, list[int]]:
    """{PSyllabus key: folds whose test split holds that entry}, for every entry in the file.

    split_audio.json has one {train, val, test} split per fold, and checkpoint_{fold}.pth
    (model/ranker.py) was trained on that fold's train split. The 5 splits are independent
    random 60/20/20 draws, not a k-fold partition: an entry can be held out by 0 to 5
    checkpoints. An empty list means every checkpoint trained or early-stopped on it.
    """
    with Path(path).open("r", encoding="utf-8") as handle:
        splits = json.load(handle)
    folds: dict[str, list[int]] = {}
    for fold, parts in sorted(splits.items(), key=lambda item: int(item[0])):
        for part, keys in parts.items():
            for key in keys:
                held = folds.setdefault(key, [])
                if part == "test":
                    held.append(int(fold))
    return folds

if __name__ == "__main__":
    import tempfile
    from collections import Counter

    # 1. Real data
    pieces = load_psyllabus()
    with DEFAULT_PATH.open(encoding="utf-8") as handle:
        n_raw = len(json.load(handle))
    print(f"loaded {len(pieces)} of {n_raw} entries ({n_raw - len(pieces)} dropped)")
    assert pieces, "no pieces loaded"
    assert all(isinstance(p, PSyllabusPiece) for p in pieces)
    assert all(p.key and p.composer and p.title for p in pieces), "required text field empty"
    assert all(LEVEL_MIN <= p.level <= LEVEL_MAX for p in pieces), "level out of range"
    assert len({p.key for p in pieces}) == len(pieces), "duplicate keys"
    assert all(isinstance(v, int) for p in pieces for v in p.related_entries.values())
    print("levels:", dict(sorted(Counter(p.level for p in pieces).items())))
    print("optional fields missing -> duration:", sum(p.duration is None for p in pieces),
          "| period:", sum(p.period is None for p in pieces),
          "| syllabus:", sum(p.syllabus is None for p in pieces))
    by_key = {p.key: p for p in pieces}
    if "Tsitsaros C.Little mazurka" in by_key:            # list-form related_entries is normalised
        assert by_key["Tsitsaros C.Little mazurka"].related_entries == {"AMEB": 3}
    print("example:", pieces[0])

    # 2. Malformed entries are dropped, valid ones kept
    bad = {
        "ok": {"composer": "Bach J.S.", "PS_title": "Minuet", "ps_rating": "2", "period": "-",
               "related_entries": [{"syllabus": "AMEB", "ps": "2"}]},
        "no composer": {"PS_title": "X", "ps_rating": "3"},
        "blank title": {"composer": "A B.", "PS_title": "  ", "ps_rating": "3"},
        "bad level": {"composer": "A B.", "PS_title": "X", "ps_rating": "hard"},
        "out of range": {"composer": "A B.", "PS_title": "X", "ps_rating": "11"},
        "no level": {"composer": "A B.", "PS_title": "X"},
        "not a dict": ["junk"],
    }
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tmp:
        json.dump(bad, tmp)
    kept = load_psyllabus(Path(tmp.name))
    Path(tmp.name).unlink()
    assert [p.key for p in kept] == ["ok"], [p.key for p in kept]
    assert kept[0].period is None and kept[0].related_entries == {"AMEB": 2}
    print("malformed-entry test: only the valid entry kept")
    print("ALL CHECKS PASSED")
