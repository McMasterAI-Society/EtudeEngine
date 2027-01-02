"""Note-level alignment of a performance to its score: a v1 stand-in for the missing aligner.

The feature code reads one folder per score–performance pair (decision.json,
baseline_alignment.csv, final_alignment.csv) written by a separate aligner ("hybrid v3") that we
don't have. This writes the same format from MAJEPPA's alignment.parquet, which holds a time map
(performance seconds → score seconds) per performance.

Each performed note is placed on the score's timeline through that map and paired with a
same-pitch score note nearby. Limits: the map only moves forward, so a repeated section comes
out as insertions (no repeat detection, unlike v3's repeat_hmm); wrong notes stay an insertion +
deletion, which the feature code pairs itself (pitch.py).

Usage (repo root):
    PYTHONPATH=src uv run python -m assessment.performance.align [--out data/alignment_batch] [--limit N]
then:  python -m assessment.performance.cli.extract_features data/alignment_batch --midi-dir data/majeppa ...
"""
from __future__ import annotations

import argparse
import bisect
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from research.src.assessment.common.io import read_csv, write_csv
from research.src.assessment.common.midi import MidiFile, read_midi
from research.src.assessment.performance.alignment import ROW_FIELDS

MATCH_WINDOW_SEC = 0.2    # max |mapped onset - score onset| (score seconds) for a same-pitch match
MIN_MAP_POINTS = 50       # time maps shorter than this (~1 s at 23 ms steps) are not used
MATCHER = "timemap_v1"
SUMMARY_FIELDS = ["score_id", "performance_id", "expertise_level", "matcher", "status"]


def load_time_maps(path: Path, performance_ids: set[str] | None = None) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """{performance_id: (perf_s, score_s)} from alignment.parquet, sorted by performance time."""
    filters = [("performance_id", "in", sorted(performance_ids))] if performance_ids else None
    df = pd.read_parquet(path, filters=filters)
    maps = {}
    for pid, g in df.groupby("performance_id", sort=False):
        g = g.sort_values("perf_s", kind="stable")
        maps[pid] = (g["perf_s"].to_numpy(dtype=float), g["score_s"].to_numpy(dtype=float))
    return maps


def _row(label: str, score_note=None, perf_note=None) -> dict:
    row = dict.fromkeys(ROW_FIELDS, "")
    row["label"] = label
    if score_note is not None:
        i, n = score_note
        row.update(score_note_id=f"s{i}", score_pitch=n.pitch, score_onset_beat=n.onset_beat)
    if perf_note is not None:
        j, n = perf_note
        row.update(performance_note_id=f"p{j}", performance_pitch=n.pitch, performance_onset_sec=n.onset_sec)
    return row


def align_notes(score: MidiFile, performance: MidiFile, perf_s: np.ndarray, score_s: np.ndarray, *,
                window: float = MATCH_WINDOW_SEC) -> list[dict]:
    """Alignment rows (ROW_FIELDS): every performed note once (match or insertion), every
    unmatched score note as a deletion.

    Candidates are (performed, score) notes of the same pitch whose onsets are within window
    once the performed onset is mapped to score time; they are taken nearest-first, each note
    used at most once. Performed notes outside the map's time range are insertions.
    """
    by_pitch: dict[int, list[tuple[float, int]]] = defaultdict(list)
    for i, n in enumerate(score.notes):
        by_pitch[n.pitch].append((n.onset_sec, i))
    for notes in by_pitch.values():
        notes.sort()

    onsets = np.array([n.onset_sec for n in performance.notes], dtype=float)
    mapped = np.interp(onsets, perf_s, score_s)
    candidates = []
    for j, n in enumerate(performance.notes):
        if not perf_s[0] <= n.onset_sec <= perf_s[-1]:
            continue
        notes, t = by_pitch.get(n.pitch, []), mapped[j]
        k = bisect.bisect_left(notes, (t - window, -1))
        while k < len(notes) and notes[k][0] <= t + window:
            candidates.append((abs(notes[k][0] - t), j, notes[k][1]))
            k += 1
    candidates.sort()

    score_of: dict[int, int] = {}
    used: set[int] = set()
    for _dt, j, i in candidates:
        if j not in score_of and i not in used:
            score_of[j] = i
            used.add(i)

    rows = [_row("match", (score_of[j], score.notes[score_of[j]]), (j, n)) if j in score_of
            else _row("insertion", None, (j, n))
            for j, n in enumerate(performance.notes)]
    rows += [_row("deletion", (i, n)) for i, n in enumerate(score.notes) if i not in used]
    return rows


def write_pair(folder: Path, rows: list[dict], decision: dict) -> None:
    """One S_XXXX_P_XXXX folder; baseline and final are the same (a single matcher)."""
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "decision.json").open("w", encoding="utf-8") as handle:
        json.dump(decision, handle)
    write_csv(folder / "baseline_alignment.csv", rows, list(ROW_FIELDS))
    write_csv(folder / "final_alignment.csv", rows, list(ROW_FIELDS))


def build_batch(data_dir: Path, out_dir: Path, *, limit: int | None = None,
                window: float = MATCH_WINDOW_SEC) -> tuple[int, list[dict]]:
    """Align every score-paired MAJEPPA performance into out_dir (batch_summary.csv + folders).

    Returns (pairs written, skipped rows with a reason); skipped pairs are listed in skipped.csv.
    """
    meta, _ = read_csv(data_dir / "metadata.csv")
    records = [r for r in meta if r["score_id"]][:limit]
    maps = load_time_maps(data_dir / "alignment.parquet", {r["performance_id"] for r in records})
    summary, skipped, scores = [], [], {}
    for r in records:
        sid, pid = r["score_id"], r["performance_id"]
        score_path, perf_path = data_dir / f"score/{sid}.mid", data_dir / f"performance/{pid}.mid"
        reason = ("no time map" if pid not in maps else
                  "time map too short" if len(maps[pid][0]) < MIN_MAP_POINTS else
                  "missing MIDI" if not (score_path.exists() and perf_path.exists()) else None)
        if reason is None:
            if sid not in scores:
                scores[sid] = read_midi(score_path)
            performance = read_midi(perf_path)
            if not scores[sid].notes or not performance.notes:
                reason = "no notes"
        if reason:
            skipped.append({"score_id": sid, "performance_id": pid, "reason": reason})
            continue
        rows = align_notes(scores[sid], performance, *maps[pid], window=window)
        matched = sum(row["label"] == "match" for row in rows)
        decision = {"matcher": MATCHER, "status": "ok", "warnings": [], "match_window_sec": window,
                    "performance_match_rate": round(matched / len(performance.notes), 6),
                    "score_match_rate": round(matched / len(scores[sid].notes), 6)}
        write_pair(out_dir / f"{sid}_{pid}", rows, decision)
        summary.append({"score_id": sid, "performance_id": pid, "expertise_level": r["expertise_level"],
                        "matcher": MATCHER, "status": "ok"})
    write_csv(out_dir / "batch_summary.csv", summary, SUMMARY_FIELDS)
    write_csv(out_dir / "skipped.csv", skipped, ["score_id", "performance_id", "reason"])
    return len(summary), skipped


def main() -> None:
    p = argparse.ArgumentParser(description="Write note alignments for MAJEPPA in the feature code's batch format.")
    p.add_argument("--data-dir", type=Path, default=Path("data/majeppa"))
    p.add_argument("--out", type=Path, default=Path("data/alignment_batch"))
    p.add_argument("--limit", type=int, help="first N score-paired performances only")
    p.add_argument("--window", type=float, default=MATCH_WINDOW_SEC)
    args = p.parse_args()
    start = time.time()
    written, skipped = build_batch(args.data_dir, args.out, limit=args.limit, window=args.window)
    reasons = defaultdict(int)
    for s in skipped:
        reasons[s["reason"]] += 1
    print(f"aligned {written} pairs into {args.out} in {time.time() - start:.0f} s; "
          f"skipped {len(skipped)} {dict(reasons)}")


if __name__ == "__main__":
    main()
