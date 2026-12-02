"""Match MAJEPPA scores to PSyllabus pieces by composer and title.

Both sides are reduced to the same keys: composer → surname, title → catalogue number
(e.g. "op10 no1", "bwv775", "k213"), so "Frederic Chopin" / "12 Etudes, Op. 10 - No. 1 in
C Major" and "Chopin F." / "Etude in C major Op 10 No 1" meet on ("chopin", "op10 no1").
Self-test (from the repo root):  PYTHONPATH=src uv run python -m assessment.difficulty.catalog.matching
"""
from __future__ import annotations

import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass

from assessment.difficulty.catalog.psyllabus import PSyllabusPiece
from assessment.difficulty.schema import Piece

# Catalogue labels, most preferred first when a title carries several
# (Scarlatti "L 173 K 185" → K; Chopin "Op. 20, B. 65" → Op).
CATALOGUES = ("op", "bwv", "k", "woo", "hob", "d", "s", "hwv", "twv", "sz", "l", "wq", "h", "b", "anh")
_ALIASES = {"opus": "op", "kv": "k", "kp": "k"}
_CATALOGUE = re.compile(
    r"\b(?:(hob)[\s.]*([ivx]+[\s.:/]*\d+)"                                  # Hob. XVI:36
    r"|(opus|op|bwv|kv|kp|k|woo|d|s|hwv|twv|sz|l|wq|h|b|anh)[\s.\-:]*(\d+[a-z]*))\b")
_NUMBER = re.compile(r"(?:\bno|\bnr|#)(?![a-z])[\s.]*(\d+)\b")              # No. 1, No1, Nr 1, #1 (not "Nos")
_KEY = re.compile(r"(?:\bin\s+)?\b[a-g](?:[\s\-]*(?:flat|sharp|b|#))?[\s\-]*(?:major|minor)\b")

_INITIALS = re.compile(r"([a-z]{1,2}[.\-]+)+|[a-z]|[.\-]+")                 # J.S., C.P.E., J.-P., Th., R
_PARTICLES = {"van", "von", "der", "de", "du", "da", "di", "la", "le"}
_SUFFIXES = {"ii", "iii", "jr", "jr.", "sr", "sr."}

MATCH_EXACT = 1.0      # same composer + same title key
MATCH_LOOSE = 0.5      # same catalogue number, one side has no "No." (e.g. a set vs one piece)


@dataclass
class Match:
    """A proposed MAJEPPA ↔ PSyllabus pairing."""
    score_id: str
    psyllabus_key: str
    level: int
    confidence: float    # 0–1; keep only confident matches as anchors


def _ascii(text: str) -> str:
    """Lowercase, accents stripped (Fauré → faure, Für → fur), apostrophes dropped."""
    decomposed = unicodedata.normalize("NFKD", text)
    stripped = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return re.sub(r"['’]", "", stripped).lower().strip()


def _name_words(name: str) -> list[str]:
    """Words of the (first) composer's name without initials and suffixes."""
    first = _ascii(name).split(" and ")[0]                     # "Andersson B. and Ulvaeus B."
    return [w for w in first.split() if not _INITIALS.fullmatch(w) and w not in _SUFFIXES]


def _first_initial(name: str) -> str | None:
    """First-name initial: "Schumann R." → "r", "Robert Schumann" → "r", "Czerny" → None."""
    tokens = _ascii(name).split(" and ")[0].split()
    initials = [t for t in tokens if _INITIALS.fullmatch(t) and t[0].isalpha()]
    if initials:
        return initials[0][0]
    words = _name_words(name)
    return words[0][0] if len(words) > 1 else None


def normalize_composer(name: str) -> str:
    """Comparable composer key: lowercase surname, accents and punctuation stripped.

    PSyllabus "Surname I." ("Bach J.S.", "Faure G.", "Falla M. de") and MAJEPPA full or
    surname-only names ("Johann Sebastian Bach", "Ludwig van Beethoven", "Czerny") both give
    the last surname word: "bach", "faure", "falla", "beethoven", "czerny". Initials are left
    out of the key because the two sides list different given names ("Mozart W." vs
    "Wolfgang Amadeus Mozart"); same-surname composers are told apart in match_pieces.
    """
    words = _name_words(name)
    words = [w for w in words if w not in _PARTICLES] or words
    return re.sub(r"[^a-z0-9]", "", words[-1]) if words else ""


def _catalogue_id(title: str) -> tuple[str, str, str | None] | None:
    """(label, number, sub-number) of the title's catalogue entry, or None if it has none.

    The sub-number is the first "No." after the catalogue number ("Op. 10 - No. 1"), else the
    last one before it ("Sonata No. 30 in E Major, Op. 109", "Prelude No 8 from ... Op 32").
    """
    text = _ascii(title)
    found: dict[str, tuple[str, int, int]] = {}
    for m in _CATALOGUE.finditer(text):
        label = m.group(1) or _ALIASES.get(m.group(3), m.group(3))
        number = re.sub(r"[\s.:/]", "", m.group(2) or m.group(4))
        found.setdefault(label, (number, m.start(), m.end()))
    if not found:
        return None
    label = min(found, key=CATALOGUES.index)
    number, start, end = found[label]
    after = _NUMBER.search(text, end)
    before = list(_NUMBER.finditer(text, 0, start))
    sub = after.group(1) if after else before[-1].group(1) if before else None
    return label, number, sub


def normalize_title(title: str) -> str:
    """Comparable title key: catalogue number + sub-number, e.g. "op10 no1", "bwv775", "hobxvi36".

    Piece type, key, nickname and movement are ignored. Titles without a catalogue number
    fall back to their words minus the key ("River Flows In You" → "river flows in you").
    """
    cid = _catalogue_id(title)
    if cid:
        label, number, sub = cid
        return f"{label}{number}" + (f" no{sub}" if sub else "")
    return " ".join(re.findall(r"[a-z0-9]+", _KEY.sub(" ", _ascii(title))))


def match_pieces(pieces: list[Piece], psyllabus: list[PSyllabusPiece], *,
                 min_confidence: float = 0.8) -> list[Match]:
    """Best PSyllabus match per MAJEPPA score, above min_confidence.

    Same composer + title key → MATCH_EXACT; otherwise the same catalogue number where one
    side has no "No." → MATCH_LOOSE. Several candidates: keep those with the composer's
    first initial (Bach J.S. vs C.P.E.), then confidence × share agreeing on the level.
    """
    by_key: dict[tuple[str, str], list[PSyllabusPiece]] = defaultdict(list)
    by_catalogue: dict[tuple[str, str, str], list[tuple[str | None, PSyllabusPiece]]] = defaultdict(list)
    for p in psyllabus:
        composer = normalize_composer(p.composer)
        by_key[composer, normalize_title(p.title)].append(p)
        cid = _catalogue_id(p.title)
        if cid:
            by_catalogue[composer, cid[0], cid[1]].append((cid[2], p))

    matches = []
    for piece in pieces:
        composer = normalize_composer(piece.composer)
        if not composer:
            continue
        candidates, confidence = by_key.get((composer, normalize_title(piece.title)), []), MATCH_EXACT
        cid = _catalogue_id(piece.title)
        if not candidates and cid:
            candidates = [p for sub, p in by_catalogue.get((composer, cid[0], cid[1]), [])
                          if sub is None or cid[2] is None]
            confidence = MATCH_LOOSE
        if not candidates:
            continue
        initial = _first_initial(piece.composer)
        candidates = [p for p in candidates if _first_initial(p.composer) == initial] or candidates
        level, agreeing = Counter(p.level for p in candidates).most_common(1)[0]
        best = next(p for p in candidates if p.level == level)
        confidence *= agreeing / len(candidates)
        if confidence >= min_confidence:
            matches.append(Match(piece.score_id, best.key, level, confidence))
    return matches


def exclusive_matches(matches: list[Match]) -> list[Match]:
    """Matches whose PSyllabus entry no other score matched.

    When several scores share an entry, it is usually a whole work (Kreisleriana → level 10)
    matched by each of its movements, so the level may not describe any single movement.
    """
    uses = Counter(m.psyllabus_key for m in matches)
    return [m for m in matches if uses[m.psyllabus_key] == 1]


if __name__ == "__main__":
    import csv
    from pathlib import Path

    from assessment.difficulty.catalog.psyllabus import load_psyllabus

    # 1. Keys: the two naming styles meet
    composers = [("Frederic Chopin", "Chopin F."), ("Johann Sebastian Bach", "Bach J.S."),
                 ("Ludwig van Beethoven", "Beethoven L."), ("Gabriel Fauré", "Faure G."),
                 ("Czerny", "Czerny C."), ("Johann Strauss II", "Strauss J."),
                 ("Manuel de Falla", "Falla M. de"), ("Ralph Vaughan Williams", "Vaughan Williams R.")]
    for majeppa, psy in composers:
        assert normalize_composer(majeppa) == normalize_composer(psy), (majeppa, psy)
    titles = [("12 Etudes, Op. 10 - No. 1 in C Major Waterfall", "Etude in C major Op 10 No 1", "op10 no1"),
              ("Nocturne No.18 in E, Op.62 No.2", "Nocturne in E major Op 62 No 2", "op62 no2"),
              ("Piano Sonata No. 30 in E Major, Op. 109 - I. Vivace", "Sonata No 30 in E major Op 109", "op109 no30"),
              ("Prelude In B Major Op32 No11", "Prelude in B major No 11 from 13 preludes Op 32", "op32 no11"),
              ("Invention-No.4-BWV-775", "Invention No 4 in D minor BWV 775", "bwv775 no4"),
              ("sonata in d minor k213", "Sonata in D minor L 108 K 213", "k213"),
              ("Bagatelles Woo 59 No 25 Für Elise", "Bagatelle in A minor WoO 59 No 25", "woo59 no25"),
              ("Scherzo No. 1 in B Minor, Op. 20, B. 65", "Scherzo No 1 in B minor Op 20", "op20 no1"),
              ("Sonata in C minor Hob XVI36", "Sonata in C minor Hob. XVI:36 - mvt 2", "hobxvi36"),
              ("River Flows In You", "River Flows in You", "river flows in you")]
    for majeppa, psy, key in titles:
        assert normalize_title(majeppa) == normalize_title(psy) == key, (majeppa, psy, key)
    assert normalize_title("Davidsbundlertanze Op 6 Nos 1 - 6") == "op6"      # a set, not "No 1"
    assert _first_initial("Robert Schumann") == _first_initial("Schumann R.") == "r"
    print("key tests passed")

    # 2. Real data (from_majeppa is still a stub, so read metadata.csv directly)
    psyllabus = load_psyllabus()
    seen: dict[str, Piece] = {}
    with Path("data/majeppa/metadata.csv").open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["score_id"] and row["score_id"] not in seen:
                seen[row["score_id"]] = Piece(row["score_id"], row["composer"], row["piece_title"])
    pieces = list(seen.values())
    psy_composers = {normalize_composer(p.composer) for p in psyllabus}
    named = [p for p in pieces if normalize_composer(p.composer)]
    print(f"{len(pieces)} MAJEPPA scores, {len(named)} with a composer, "
          f"{sum(normalize_composer(p.composer) in psy_composers for p in named)} of those "
          f"with that composer in PSyllabus")
    every = match_pieces(pieces, psyllabus, min_confidence=0.0)
    kept = match_pieces(pieces, psyllabus)
    assert len({m.score_id for m in every}) == len(every), "more than one match per score"
    assert all(m.confidence >= 0.8 for m in kept) and len(kept) <= len(every)
    print(f"matches: {len(kept)} at confidence >= 0.8, {len(every)} at any confidence")
    print("confidence:", dict(sorted(Counter(round(m.confidence, 2) for m in every).items(), reverse=True)))
    by_psy = {p.key: p for p in psyllabus}
    for m in kept[::max(1, len(kept) // 15)]:
        print(f"  {seen[m.score_id].composer} | {seen[m.score_id].title}  ->  "
              f"{by_psy[m.psyllabus_key].title}  [level {m.level}, {m.confidence:.2f}]")
    print("ALL CHECKS PASSED")
