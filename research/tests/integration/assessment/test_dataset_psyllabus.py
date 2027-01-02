import json
from pathlib import Path

import pytest

from research.src.assessment.difficulty.catalog.psyllabus import (
    DEFAULT_PATH,
    LEVEL_MAX,
    LEVEL_MIN,
    PSyllabusPiece,
    load_psyllabus,
)


@pytest.mark.skipif(not DEFAULT_PATH.exists(), reason="PSyllabus dataset not present locally")
def test_default_psyllabus_dataset_invariants() -> None:
    pieces = load_psyllabus()
    raw = json.loads(DEFAULT_PATH.read_text(encoding="utf-8"))

    assert pieces
    assert len(pieces) <= len(raw)
    assert all(isinstance(p, PSyllabusPiece) for p in pieces)
    assert all(p.key and p.composer and p.title for p in pieces)
    assert all(LEVEL_MIN <= p.level <= LEVEL_MAX for p in pieces)
    assert len({p.key for p in pieces}) == len(pieces)
    assert all(isinstance(v, int) for p in pieces for v in p.related_entries.values())