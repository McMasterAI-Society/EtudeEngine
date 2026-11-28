import unittest

from assessment.performance.alignment import note_consistency, row_notes
from src.scripts.majeppa_alignment import deduplicate_baseline_rows


def match(score_id, performance_id, beat, time):
    return {
        'label': 'match',
        'score_note_id': score_id,
        'performance_note_id': performance_id,
        'score_pitch': 60,
        'performance_pitch': 60,
        'score_onset_beat': beat,
        'performance_onset_sec': time,
    }


class AlignmentNoteIDTests(unittest.TestCase):
    def test_exact_duplicate_does_not_imply_incomplete_coverage(self):
        first = match('s1', 'p1', 0, 0.5)
        repeat = match('s1', 'p2', 0, 5.0)
        rows = [first, repeat, first.copy()]
        scores, perfs, _ = row_notes(rows)

        self.assertEqual(note_consistency(rows, scores, perfs), {'duplicate_performance_note_rows'})
        unique_rows = deduplicate_baseline_rows(rows)
        self.assertEqual(unique_rows, [first, repeat])
        self.assertEqual(note_consistency(unique_rows, scores, perfs), set())

    def test_conflicting_matches_survive_and_missing_note_is_reported(self):
        first = match('s1', 'p1', 0, 0.5)
        conflict = match('s2', 'p1', 1, 0.5)
        missing = match('s3', 'p2', 2, 1.5)
        scores, perfs, _ = row_notes([first, conflict, missing])

        rows = deduplicate_baseline_rows([first, conflict])
        self.assertEqual(rows, [first, conflict])
        self.assertEqual(note_consistency(rows, scores, perfs), {
            'duplicate_performance_note_rows', 'incomplete_performance_note_coverage',
        })
