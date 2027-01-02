import pytest

from research.src.assessment.performance.alignment import note_consistency, row_notes
from research.src.scripts.majeppa_alignment import deduplicate_baseline_rows


@pytest.fixture
def make_match():
    def _make_match(score_id: str, performance_id: str, beat: float, time: float) -> dict:
        return {
            "label": "match",
            "score_note_id": score_id,
            "performance_note_id": performance_id,
            "score_pitch": 60,
            "performance_pitch": 60,
            "score_onset_beat": beat,
            "performance_onset_sec": time,
        }

    return _make_match


def test_exact_duplicate_does_not_imply_incomplete_coverage(make_match):
    first = make_match("s1", "p1", 0, 0.5)
    repeat = make_match("s1", "p2", 0, 5.0)
    rows = [first, repeat, first.copy()]
    scores, perfs, _ = row_notes(rows)

    assert note_consistency(rows, scores, perfs) == {"duplicate_performance_note_rows"}

    unique_rows = deduplicate_baseline_rows(rows)
    assert unique_rows == [first, repeat]
    assert note_consistency(unique_rows, scores, perfs) == set()


def test_conflicting_matches_survive_and_missing_note_is_reported(make_match):
    first = make_match("s1", "p1", 0, 0.5)
    conflict = make_match("s2", "p1", 1, 0.5)
    missing = make_match("s3", "p2", 2, 1.5)
    scores, perfs, _ = row_notes([first, conflict, missing])

    rows = deduplicate_baseline_rows([first, conflict])
    assert rows == [first, conflict]
    assert note_consistency(rows, scores, perfs) == {
        "duplicate_performance_note_rows",
        "incomplete_performance_note_coverage",
    }