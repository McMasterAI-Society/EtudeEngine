import json
from pathlib import Path

from research.src.assessment.difficulty.catalog.psyllabus import load_psyllabus


def test_load_psyllabus_filters_malformed_and_normalizes_entries(tmp_path: Path) -> None:
    payload = {
        "ok": {
            "composer": "Bach J.S.",
            "PS_title": "Minuet",
            "ps_rating": "2",
            "period": "-",
            "related_entries": [{"syllabus": "AMEB", "ps": "2"}],
        },
        "no composer": {"PS_title": "X", "ps_rating": "3"},
        "blank title": {"composer": "A B.", "PS_title": "  ", "ps_rating": "3"},
        "bad level": {"composer": "A B.", "PS_title": "X", "ps_rating": "hard"},
        "out of range": {"composer": "A B.", "PS_title": "X", "ps_rating": "11"},
        "no level": {"composer": "A B.", "PS_title": "X"},
        "not a dict": ["junk"],
    }
    json_path = tmp_path / "psyllabus.json"
    json_path.write_text(json.dumps(payload), encoding="utf-8")

    kept = load_psyllabus(json_path)

    assert [p.key for p in kept] == ["ok"]
    assert kept[0].period is None
    assert kept[0].related_entries == {"AMEB": 2}