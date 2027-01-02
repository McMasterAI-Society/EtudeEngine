"""MAJEPPA hybrid alignment v3: retain mistakes, separately audit structure and coverage.

Recommended: reassess already-processed alignments WITHOUT rerunning 566 MIDIs:
    python majeppa_hybrid_alignment_v3.py --reassess-existing hybrid_batch --outdir hybrid_batch_v3

For new single performance:
    python majeppa_hybrid_alignment_v3.py metadata.csv score.zip performance.zip --performance P_4120

For a new batch (reruns note alignment; only if you really need to):
    python majeppa_hybrid_alignment_v3.py metadata.csv score.zip performance.zip --batch --pool three --min-coverage 0.80 --outdir hybrid_batch_new

Interpretation:
  - A match is an ALGORITHM'S note correspondence, not a correct note.
  - Low match coverage may reflect REAL mistakes. It is NOT low alignment confidence.
  - An HMM is considered only for a sustained contiguous block of unmatched notes.
  - Accepting HMM requires a plausible backward score jump in the block, recovery
    of most notes there, and preservation of other correspondences. Merely
    matching more notes is never enough.
  - A jump can be an intentional written repeat OR an accidental restart.
    We never automatically judge the musician for it or erase it as a signal.
  - Baseline and HMM outputs are retained for audit. Feature extraction later
    must use raw unmatched and mismatch signals; don't treat HMM coverage as skill.

The offline reassessment mode reads existing baseline_alignment.csv,
repeat_aware_alignment.csv and decision.json, creates a separate self-contained
output folder, and does NOT change or delete the original hybrid_batch.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import sys
import tempfile
import traceback
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median

GROUP_FOR_LEVEL = {
    "adult_beginner": "beginner", "child_beginner": "beginner",
    "adult_intermediate": "intermediate",
    "piano_teacher": "advanced", "child_professional": "advanced", "virtuoso": "advanced",
}
CSV_FIELDS = (
    "label", "score_note_id", "performance_note_id", "score_pitch",
    "performance_pitch", "score_onset_beat", "performance_onset_sec",
)


def num(val):
    if val is None or val == "":
        return None
    try:
        n = float(val)
        return n if math.isfinite(n) else None
    except (TypeError, ValueError):
        return None


def extract_one(archive: Path, identifier: str, directory: Path) -> Path:
    wanted = f"{identifier}.mid".casefold()
    with zipfile.ZipFile(archive) as z:
        hits = [name for name in z.namelist() if not name.endswith("/")
                and Path(name).name.casefold() == wanted]
        if len(hits) != 1:
            raise FileNotFoundError(f"{archive}: expected exactly one {wanted}, found {len(hits)}")
        destination = directory / f"{identifier}.mid"
        with z.open(hits[0]) as src, destination.open("wb") as dst:
            shutil.copyfileobj(src, dst)
    return destination


def metadata_rows(metadata: Path) -> list[dict]:
    with metadata.open(newline="", encoding="utf-8-sig") as fh:
        return list(csv.DictReader(fh))


def choose_one(rows: list[dict], score_id: str, perf_id: str) -> dict:
    matches = [r for r in rows if r.get("score_id", "").strip() == score_id
               and r.get("performance_id", "").strip() == perf_id]
    if len(matches) != 1:
        raise ValueError(f"Expected one metadata row for {score_id}/{perf_id}, got {len(matches)}")
    return matches[0]


def choose_batch(rows: list[dict], pool: str, coverage: float,
                 score_filter: str | None) -> tuple[list[dict], int]:
    """Same source-dedup/three-group eligibility as earlier MAJEPPA pool scripts.

    This may not reproduce another study's 566 exactly if its metadata, grouping,
    or source deduplication choices differ. Print the number actually selected.
    """
    best = {}
    conflicts = set()
    for r in rows:
        sid = (r.get("score_id") or "").strip()
        rid = (r.get("recording_id") or r.get("performance_id") or "").strip()
        group = GROUP_FOR_LEVEL.get((r.get("expertise_level") or "").strip())
        cov = num(r.get("score_coverage"))
        if not sid or not rid or not group or cov is None or cov < coverage:
            continue
        if score_filter and sid != score_filter:
            continue
        key = (sid, rid)
        if key in conflicts:
            continue
        prev = best.get(key)
        if prev is not None and GROUP_FOR_LEVEL.get(prev["expertise_level"]) != group:
            conflicts.add(key)
            best.pop(key, None)
            continue
        if prev is None or cov > (num(prev.get("score_coverage")) or 0):
            best[key] = r

    count_by_score = defaultdict(Counter)
    for r in best.values():
        count_by_score[r["score_id"]][GROUP_FOR_LEVEL[r["expertise_level"]]] += 1
    if pool == "three":
        eligible = {s for s, c in count_by_score.items()
                    if all(c[g] >= 1 for g in ("beginner", "intermediate", "advanced"))}
    else:
        eligible = set(count_by_score)
    by_source = {}
    for r in best.values():
        if r["score_id"] not in eligible:
            continue
        rid = (r.get("recording_id") or r["performance_id"]).strip()
        prev = by_source.get(rid)
        if prev is None or (num(r.get("score_coverage")) or 0) > (num(prev.get("score_coverage")) or 0):
            by_source[rid] = r
    selected = sorted(by_source.values(), key=lambda r: (
        r.get("score_id", ""), GROUP_FOR_LEVEL.get(r.get("expertise_level", ""), ""),
        r.get("performance_id", ""),
    ))
    return selected, len(eligible)


def note_index(note_array):
    return {str(n["id"]): n for n in note_array}


def getfield(note, field):
    if note is None or field not in note.dtype.names:
        return ""
    val = note[field]
    return val.item() if hasattr(val, "item") else val


def expand(alignment, score_notes, perf_notes):
    """Create audit rows. Score notes may repeat; performance notes should not."""
    s_idx, p_idx = note_index(score_notes), note_index(perf_notes)
    rows, unknown_score, unknown_perf = [], set(), set()
    for a in alignment if alignment is not None else []:
        if not isinstance(a, dict):
            raise TypeError(f"Unexpected alignment element {type(a)}: {a!r}")
        sid, pid = a.get("score_id"), a.get("performance_id")
        s = s_idx.get(str(sid)) if sid is not None else None
        p = p_idx.get(str(pid)) if pid is not None else None
        if sid is not None and s is None:
            unknown_score.add(str(sid))
        if pid is not None and p is None:
            unknown_perf.add(str(pid))
        rows.append({
            "label": a.get("label", "unknown"),
            "score_note_id": "" if sid is None else str(sid),
            "performance_note_id": "" if pid is None else str(pid),
            "score_pitch": getfield(s, "pitch"),
            "performance_pitch": getfield(p, "pitch"),
            "score_onset_beat": getfield(s, "onset_beat"),
            "performance_onset_sec": getfield(p, "onset_sec"),
        })
    return rows, unknown_score, unknown_perf


def deduplicate_baseline_rows(rows: list[dict]) -> list[dict]:
    """Keep the first copy of each DualDTW row and preserve conflicting rows."""
    seen = set()
    unique_rows = []
    for row in rows:
        key = tuple(row[field] for field in CSV_FIELDS)
        if key not in seen:
            seen.add(key)
            unique_rows.append(row)
    return unique_rows


def write_csv(path: Path, rows: list[dict], columns=CSV_FIELDS):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def match_map(rows: list[dict]) -> dict[str, str]:
    return {r["performance_note_id"]: r["score_note_id"] for r in rows
            if r["label"] == "match" and r["performance_note_id"] and r["score_note_id"]}


def insertion_clusters(rows: list[dict], gap_seconds: float = 2.0) -> list[dict]:
    """Cluster unmatched notes by *performance* time, not estimated score beat.

    Interleaved matched notes do not break a cluster. This identifies a candidate
    anomalous interval, not a confirmed written repeat or performance mistake.
    """
    insertions = sorted({(float(t), r["performance_note_id"])
                         for r in rows if r["label"] == "insertion"
                         if (t := num(r["performance_onset_sec"])) is not None
                         and r["performance_note_id"]})
    clusters: list[list[tuple[float, str]]] = []
    for t, pid in insertions:
        if not clusters or t - clusters[-1][-1][0] > gap_seconds:
            clusters.append([])
        clusters[-1].append((t, pid))
    result = [{"start": round(c[0][0], 4), "end": round(c[-1][0], 4),
               "duration": round(c[-1][0] - c[0][0], 4), "count": len(c)}
              for c in clusters]
    return sorted(result, key=lambda c: (-c["count"], c["start"]))


def has_suspicious_unmatched_passage(
        rows: list[dict], perf_note_count: int, *,
        insertion_rate_threshold: float = 0.10,
        min_cluster_notes: int = 30,
        min_cluster_seconds: float = 5.0,
        cluster_gap_seconds: float = 2.0) -> dict:
    """Flag unusually dense/long unmatched material; conservative review trigger.

    High scattered insertion rate triggers review too; it does *not* by itself
    constitute evidence of a repeat. Thresholds are tunable, not learned.
    """
    inserted = {r["performance_note_id"] for r in rows
                if r["label"] == "insertion" and r["performance_note_id"]}
    rate = len(inserted) / perf_note_count if perf_note_count else 0.0
    clusters = insertion_clusters(rows, cluster_gap_seconds)
    major = [c for c in clusters
             if c["count"] >= min_cluster_notes and c["duration"] >= min_cluster_seconds]
    rate_flag = rate >= insertion_rate_threshold and len(inserted) >= 15
    reasons = []
    if major:
        reasons.append(f"{len(major)} sustained unmatched cluster(s)")
    if rate_flag:
        reasons.append(f"insertion rate {rate:.1%} >= {insertion_rate_threshold:.0%}")
    return {
        "flagged": bool(major or rate_flag),
        "reasons": reasons,
        "insertion_count": len(inserted), "insertion_rate": round(rate, 5),
        "major_clusters": major, "largest_clusters": clusters[:6],
    }


def backward_movements(rows: list[dict], jump_beats: float = 8.0) -> list[dict]:
    """Approximate large backward score transitions in performed-time order.

    Group near-simultaneous notes to avoid inventing jumps inside chords.
    """
    grouped = defaultdict(list)
    for r in rows:
        if r["label"] != "match":
            continue
        t, beat = num(r["performance_onset_sec"]), num(r["score_onset_beat"])
        if t is not None and beat is not None:
            grouped[round(t, 2)].append(beat)
    points = [(t, median(beats)) for t, beats in sorted(grouped.items())]
    return [{"from_sec": a, "to_sec": b, "from_beat": round(beat_a, 3),
             "to_beat": round(beat_b, 3), "jump_beats": round(beat_a-beat_b, 3)}
            for (a, beat_a), (b, beat_b) in zip(points, points[1:])
            if beat_a-beat_b >= jump_beats]


def in_cluster(t: float | None, cluster: dict, margin: float = 0.0) -> bool:
    return t is not None and cluster["start"]-margin <= t <= cluster["end"]+margin


def score_pitch_disagreement(rows: list[dict]) -> dict:
    """Pitch disagreement among matched pairs: candidate error, not proof."""
    matches = [r for r in rows if r.get("label") == "match"]
    known = [r for r in matches if num(r.get("score_pitch")) is not None
             and num(r.get("performance_pitch")) is not None]
    disagree = sum(num(r["score_pitch"]) != num(r["performance_pitch"])
                   for r in known)
    return {"matched_pairs": len(matches), "pitch_compared_pairs": len(known),
            "pitch_mismatched_pairs": disagree,
            "pitch_mismatch_fraction": round(disagree / len(known), 6) if known else None}


def performance_signals(baseline_rows: list[dict], chosen_rows: list[dict],
                        baseline_flag: dict, *, jumps: list[dict] | None = None) -> dict:
    """Expose observations, without automatically converting them to mistakes."""
    bc = Counter(r["label"] for r in baseline_rows)
    cc = Counter(r["label"] for r in chosen_rows)
    return {
        "baseline_observations": {
            "unmatched_score_note_rows": bc["deletion"],
            "unmatched_performed_note_rows": bc["insertion"],
            **score_pitch_disagreement(baseline_rows),
        },
        "selected_alignment_observations": {
            "unmatched_score_note_rows": cc["deletion"],
            "unmatched_performed_note_rows": cc["insertion"],
            **score_pitch_disagreement(chosen_rows),
        },
        "baseline_unmatched_clusters": baseline_flag.get("major_clusters", []),
        "possible_backward_score_jumps": jumps or [],
        "possible_repeat_or_restart": bool(jumps),
        "repeat_intent": "unknown; could be written repeat, another edition, or accidental restart" if jumps else "not established",
        "interpretation": "Unmatched notes, mismatched pitches and jumps are CANDIDATE features, not verified errors.",
    }


def compare_repeat_alignment(
        baseline_rows: list[dict], hmm_rows: list[dict], *,
        expected_perf: int, major_clusters: list[dict],
        unknown_score: set | None = None, unknown_perf: set | None = None,
        min_match_gain: float = 0.05, min_gain_notes: int = 15,
        min_recovered_pitch_agreement: float = 0.80,
        min_outside_agreement: float = 0.85,
        min_outside_retention: float = 0.90,
        min_cluster_recovery: float = 0.65) -> dict:
    """Compare score correspondence *plausibility*, not musical correctness.

    Structural evidence is required for auto-selection: a sustained block of
    unmatched notes, large back-jump into an earlier score section inside it,
    most of the block recovered, and no major outside-match disruption.
    More matches alone CANNOT approve HMM.
    """
    baseline_map, hmm_map = match_map(baseline_rows), match_map(hmm_rows)
    base_count, hmm_count = len(baseline_map), len(hmm_map)
    gain_count = hmm_count - base_count
    gain_fraction = gain_count / expected_perf if expected_perf else 0.0

    new_ids = set(hmm_map) - set(baseline_map)
    recovered = [r for r in hmm_rows if r["label"] == "match"
                 and r["performance_note_id"] in new_ids]
    rvalid = [r for r in recovered if num(r.get("score_pitch")) is not None
              and num(r.get("performance_pitch")) is not None]
    recovered_pitch_agreement = (
        sum(num(r["score_pitch"]) == num(r["performance_pitch"]) for r in rvalid) / len(rvalid)
        if rvalid else 0.0
    )
    all_matches = [r for r in hmm_rows if r["label"] == "match"]
    allvalid = [r for r in all_matches if num(r.get("score_pitch")) is not None
                and num(r.get("performance_pitch")) is not None]
    overall_pitch_agreement = (
        sum(num(r["score_pitch"]) == num(r["performance_pitch"]) for r in allvalid) / len(allvalid)
        if allvalid else 0.0
    )

    pids = [r["performance_note_id"] for r in hmm_rows
            if r["label"] in ("match", "insertion") and r["performance_note_id"]]
    ids_are_valid = (not unknown_score and not unknown_perf
                     and len(pids) == expected_perf
                     and len(set(pids)) == expected_perf
                     and len(hmm_map) == len(all_matches))
    gain_is_substantial = (gain_count >= min_gain_notes
                           and gain_fraction >= min_match_gain)
    recovered_pitch_is_plausible = (bool(recovered)
                                    and len(rvalid) == len(recovered)
                                    and len(allvalid) == len(all_matches)
                                    and recovered_pitch_agreement >= min_recovered_pitch_agreement)

    jumps = backward_movements(hmm_rows)
    structural_jumps = [j for j in jumps if any(
        in_cluster(j["to_sec"], c, margin=3.0) for c in major_clusters)]
    outside_jumps = [j for j in jumps if j not in structural_jumps]
    structural_evidence = bool(major_clusters and structural_jumps)

    baseline_insertions = {r["performance_note_id"]: num(r["performance_onset_sec"])
                           for r in baseline_rows
                           if r["label"] == "insertion" and r["performance_note_id"]}
    cluster_pids = {pid for pid, t in baseline_insertions.items()
                    if any(in_cluster(t, c) for c in major_clusters)}
    cluster_recovered = len(cluster_pids & set(hmm_map))
    cluster_recovery_rate = (cluster_recovered / len(cluster_pids) if cluster_pids else 0.0)
    region_recovered = (len(cluster_pids) >= min_gain_notes
                        and cluster_recovered >= min_gain_notes
                        and cluster_recovery_rate >= min_cluster_recovery)

    baseline_times = {r["performance_note_id"]: num(r["performance_onset_sec"])
                      for r in baseline_rows if r["performance_note_id"]}
    outside_baseline = {pid for pid in baseline_map if not any(
        in_cluster(baseline_times.get(pid), c, margin=1.0) for c in major_clusters)}
    shared_outside = outside_baseline & set(hmm_map)
    outside_agreement = (sum(baseline_map[pid] == hmm_map[pid] for pid in shared_outside)
                         / len(shared_outside) if shared_outside else 0.0)
    outside_retention = (len(shared_outside) / len(outside_baseline)
                         if outside_baseline else 0.0)
    outside_is_stable = (bool(outside_baseline)
                         and outside_agreement >= min_outside_agreement
                         and outside_retention >= min_outside_retention)

    checks = {
        "sustained_cluster_and_backward_jump": structural_evidence,
        "recovered_most_of_suspected_cluster": region_recovered,
        "outside_correspondences_preserved": outside_is_stable,
        "gain_is_substantial": gain_is_substantial,
        "recovered_pitch_is_plausible": recovered_pitch_is_plausible,
        "ids_are_valid": ids_are_valid,
    }
    descriptions = {
        "sustained_cluster_and_backward_jump": "No backward score jump within a sustained unmatched region.",
        "recovered_most_of_suspected_cluster": f"Only {cluster_recovery_rate:.1%} of clustered unmatched notes recovered.",
        "outside_correspondences_preserved": f"Outside correspondence agreement/retention only {outside_agreement:.1%}/{outside_retention:.1%}.",
        "gain_is_substantial": f"Coverage gain only {gain_fraction:.1%} ({gain_count} notes).",
        "recovered_pitch_is_plausible": f"Recovered pitch agreement {recovered_pitch_agreement:.1%} below {min_recovered_pitch_agreement:.0%} heuristic.",
        "ids_are_valid": "HMM has duplicate, missing, or unknown performed/score note IDs.",
    }
    reasons = [descriptions[k] for k, passed in checks.items() if not passed]
    warnings = []
    if outside_jumps:
        warnings.append(f"HMM has {len(outside_jumps)} backward score jump(s) outside candidate passage(s); intent unknown.")
    if overall_pitch_agreement < 0.95:
        warnings.append(f"HMM has {1-overall_pitch_agreement:.1%} pitch-disagreeing match rows; do not treat matches as correct notes.")
    if structural_jumps:
        warnings.append("Detected repeat-like score jump may be intentional or an accidental restart; keep as a signal.")
    return {
        "accepted": all(checks.values()),
        "coverage_gain_notes": gain_count,
        "coverage_gain_fraction": round(gain_fraction, 6),
        "newly_matched_notes": len(new_ids),
        "recovered_pitch_agreement": round(recovered_pitch_agreement, 6),
        "overall_pitch_agreement": round(overall_pitch_agreement, 6),
        "cluster_unmatched_note_count": len(cluster_pids),
        "cluster_notes_recovered": cluster_recovered,
        "cluster_recovery_rate": round(cluster_recovery_rate, 6),
        "outside_agreement": round(outside_agreement, 6),
        "outside_retention": round(outside_retention, 6),
        "backward_jumps": jumps,
        "candidate_structural_jumps": structural_jumps,
        "unexplained_backward_jumps": outside_jumps,
        "warnings": warnings,
        "reasons": reasons,
        "checks": checks,
    }


def stats(rows: list[dict], perf_count: int) -> dict:
    counts = Counter(r["label"] for r in rows)
    unique_matched = {r["performance_note_id"] for r in rows
                      if r["label"] == "match" and r["performance_note_id"]}
    return {"match_rows": counts["match"], "deletions": counts["deletion"],
            "insertions": counts["insertion"], "unique_performance_matches": len(unique_matched),
            "performance_notes": perf_count,
            "match_rate": round(len(unique_matched) / perf_count, 6) if perf_count else 0.0}


def summarize_decision(decision: dict) -> dict:
    s = decision.get("performance_signals", {})
    bs = s.get("baseline_observations", {})
    sel = s.get("selected_alignment_observations", {})
    return {"score_id": decision.get("score_id"), "performance_id": decision.get("performance_id"),
            "expertise_level": decision.get("expertise_level"),
            "status": decision.get("status"), "matcher": decision.get("matcher"),
            "baseline_insertions": decision.get("baseline", {}).get("insertions"),
            "baseline_deletions": decision.get("baseline", {}).get("deletions"),
            "baseline_pitch_mismatches": bs.get("pitch_mismatched_pairs"),
            "hmm_insertions": decision.get("repeat_aware", {}).get("insertions"),
            "selected_insertions": sel.get("unmatched_performed_note_rows"),
            "selected_pitch_mismatches": sel.get("pitch_mismatched_pairs"),
            "baseline_match_rate": decision.get("baseline", {}).get("match_rate"),
            "hmm_match_rate": decision.get("repeat_aware", {}).get("match_rate"),
            "selected_match_rate": decision.get("selected_match_rate"),
            "suspected_structural_jump_count": len(s.get("possible_backward_score_jumps", [])),
            "possible_repeat_or_restart": s.get("possible_repeat_or_restart", False),
            "warning_count": len(decision.get("warnings", [])),
            "warnings": " | ".join(decision.get("warnings", [])),
            "reason": decision.get("reason", "")}


SUMMARY_FIELDS = ("score_id", "performance_id", "expertise_level", "status", "matcher",
                  "baseline_insertions", "baseline_deletions", "baseline_pitch_mismatches",
                  "hmm_insertions", "selected_insertions", "selected_pitch_mismatches",
                  "baseline_match_rate", "hmm_match_rate", "selected_match_rate",
                  "suspected_structural_jump_count", "possible_repeat_or_restart",
                  "warning_count", "warnings", "reason")


def decide_from_rows(baseline_rows: list[dict], hmm_rows: list[dict] | None,
                     perf_count: int, args, *,
                     score_id: str, performance_id: str,
                     expertise_level: str | None = None,
                     source: str | None = None,
                     unknown_score: set | None = None, unknown_perf: set | None = None) -> tuple[dict, list[dict]]:
    """Reusable decision logic for freshly computed and saved alignments.

    Keeps original note deviations even when HMM is chosen. A low coverage rate
    is only descriptive: neither poor alignment nor poor playing is asserted.
    """
    base_stats = stats(baseline_rows, perf_count)
    suspect = has_suspicious_unmatched_passage(
        baseline_rows, perf_count,
        insertion_rate_threshold=args.insertion_rate_threshold,
        min_cluster_notes=args.min_cluster_notes,
        min_cluster_seconds=args.min_cluster_seconds,
        cluster_gap_seconds=args.cluster_gap_seconds)
    high_coverage = base_stats["match_rate"] >= args.baseline_match_threshold
    decision = {"score_id": score_id, "performance_id": performance_id,
                "expertise_level": expertise_level, "source": source,
                "matcher": "dual_dtw",
                "status": "baseline_high_coverage" if high_coverage else "baseline_low_coverage",
                "warnings": [], "baseline_match_threshold": args.baseline_match_threshold,
                "baseline_coverage_category": "high" if high_coverage else "low",
                "baseline": base_stats, "suspicion": suspect,
                "selection_policy": "v3_structural_evidence_not_match_rate",
                "reason": "Original note correspondences retained; coverage is descriptive, not alignment confidence."}
    if hmm_rows is not None:
        decision["repeat_aware"] = stats(hmm_rows, perf_count)
        if not suspect["major_clusters"]:
            decision["reason"] = "No sustained unmatched section supporting a structural repeat; baseline retained."
            decision["hmm_diagnostic_jumps"] = backward_movements(hmm_rows)
        else:
            selection = compare_repeat_alignment(
                baseline_rows, hmm_rows, expected_perf=perf_count,
                major_clusters=suspect["major_clusters"],
                unknown_score=unknown_score, unknown_perf=unknown_perf,
                min_match_gain=args.min_match_gain,
                min_gain_notes=args.min_gain_notes,
                min_recovered_pitch_agreement=args.min_recovered_pitch_agreement,
                min_outside_agreement=args.min_outside_agreement,
                min_outside_retention=args.min_outside_retention,
                min_cluster_recovery=args.min_cluster_recovery)
            decision["selection"] = selection
            decision["warnings"].extend(selection["warnings"])
            if selection["accepted"]:
                decision.update({"matcher": "repeat_hmm", "status": "repeat_candidate",
                                 "reason": "HMM has evidence of an aligned repeated passage; intention unverified."})
            else:
                decision["warnings"].extend(selection["reasons"])
                decision["reason"] = "HMM not structurally supported; original note evidence retained."
    chosen = hmm_rows if decision["matcher"] == "repeat_hmm" else baseline_rows
    # Do not turn *rejected* HMM jumps into apparent player restarts.
    candidate_jumps = (decision.get("selection", {}).get("backward_jumps")
                       or decision.get("hmm_diagnostic_jumps") or [])
    selected_jumps = candidate_jumps if decision["matcher"] == "repeat_hmm" else []
    if candidate_jumps and not selected_jumps:
        decision["rejected_hmm_candidate_jumps"] = candidate_jumps
    decision["performance_signals"] = performance_signals(
        baseline_rows, chosen, suspect, jumps=selected_jumps)
    decision["selected_match_rate"] = stats(chosen, perf_count)["match_rate"]
    decision["warnings"] = list(dict.fromkeys(decision["warnings"]))
    return decision, chosen


def do_alignment(row: dict, args, pt, pa, hmm_class, repeat_identifier_class,
                 outdir: Path) -> dict:
    sid, pid = row["score_id"], row["performance_id"]
    print(f"\n=== {sid} / {pid} | {row.get('expertise_level')} | {row.get('recording_type')} ===", flush=True)
    print(f"{row.get('composer')} — {row.get('piece_title')}")
    outdir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        score_path = extract_one(args.score_zip, sid, directory)
        perf_path = extract_one(args.performance_zip, pid, directory)
        score = pt.load_score_midi(str(score_path), part_voice_assign_mode=4)
        performance = pt.load_performance_midi(str(perf_path), merge_tracks=True)
        sna = score.note_array(include_grace_notes=True)
        pna = performance.note_array()
        print(f"MIDI notes: score={len(sna)}, performance={len(pna)}")
        baseline = pa.DualDTWNoteMatcher()(sna, pna)
        base_rows, missing_s, missing_p = expand(baseline, sna, pna)
        raw_row_count = len(base_rows)
        base_rows = deduplicate_baseline_rows(base_rows)
        if len(base_rows) < raw_row_count:
            print(f"Removed {raw_row_count - len(base_rows)} identical DualDTW rows.")
        write_csv(outdir / "baseline_alignment.csv", base_rows)
        bstats = stats(base_rows, len(pna))
        suspect = has_suspicious_unmatched_passage(
            base_rows, len(pna), insertion_rate_threshold=args.insertion_rate_threshold,
            min_cluster_notes=args.min_cluster_notes,
            min_cluster_seconds=args.min_cluster_seconds,
            cluster_gap_seconds=args.cluster_gap_seconds)
        print(f"Baseline: {bstats['match_rows']} match, {bstats['deletions']} deletion, "
              f"{bstats['insertions']} insertion | coverage={bstats['match_rate']:.1%}")
        if suspect["major_clusters"]:
            for c in suspect["major_clusters"][:5]:
                print(f"  Sustained unmatched material: {c['start']:.2f}–{c['end']:.2f}s, {c['count']} notes")
        elif bstats["match_rate"] < args.baseline_match_threshold:
            print("  Lower coverage, but NO sustained unmatched passage: could be real playing deviations.")
        if args.try_repeatidentifier and not args.skip_repeatidentifier and suspect["major_clusters"]:
            try:
                repeat_id = repeat_identifier_class()(score, performance)
                print(f"  RepeatIdentifier diagnostic: {str(repeat_id)[:200]}")
            except Exception as exc:
                print(f"  RepeatIdentifier unavailable: {type(exc).__name__}: {exc}")
        hmm_rows = None
        unknown_s, unknown_p = set(), set()
        # Main policy change: low coverage alone must NEVER force HMM.
        run_hmm = bool(suspect["major_clusters"] or args.force_hmm) and not args.skip_hmm
        hmm_error = None
        if run_hmm:
            print("Running repeat-aware HMM to TEST a structural hypothesis...", flush=True)
            try:
                matcher = hmm_class(unfold_score=False, consider_parallel_sections=False,
                                    score_identifier=sid)
                aligned = matcher(score, performance)
                if aligned is None or len(aligned) == 0:
                    raise ValueError("HMM returned an empty alignment")
                hmm_rows, unknown_s, unknown_p = expand(aligned, sna, pna)
                write_csv(outdir / "repeat_aware_alignment.csv", hmm_rows)
                hs = stats(hmm_rows, len(pna))
                print(f"HMM: {hs['match_rows']} match, {hs['deletions']} deletion, "
                      f"{hs['insertions']} insertion | coverage={hs['match_rate']:.1%}")
            except Exception as exc:
                hmm_error = f"HMM error: {type(exc).__name__}: {exc}"
                print(hmm_error, file=sys.stderr)
                traceback.print_exc(limit=3)

        decision, selected_rows = decide_from_rows(
            base_rows, hmm_rows, len(pna), args, score_id=sid, performance_id=pid,
            expertise_level=row.get("expertise_level"), source=row.get("youtube_url"),
            unknown_score=unknown_s, unknown_perf=unknown_p)
        if missing_s or missing_p:
            decision["warnings"].append("Baseline refers to unknown note IDs.")
        if hmm_error:
            decision["warnings"].append(hmm_error)
        if args.skip_hmm and suspect["major_clusters"]:
            decision["warnings"].append("HMM disabled; possible structural difference untested.")
        write_csv(outdir / "final_alignment.csv", selected_rows)
        with (outdir / "decision.json").open("w", encoding="utf-8") as fh:
            json.dump(decision, fh, indent=2, ensure_ascii=False)
        print(f"Decision: {decision['status']} | {decision['matcher']} | "
              f"coverage {decision['selected_match_rate']:.1%}; "
              "NOT a proficiency rating.")
        for warning in decision["warnings"][:8]:
            print(f"  NOTE: {warning}")
        print(f"Saved: {outdir.resolve()}")
        return decision


def reassess_existing(args) -> None:
    """Re-evaluate existing 566 recorded alignments WITHOUT running Partitura.

    Copies the original raw baseline/HMM files into NEW result directories. That
    makes the new dataset self-contained and keeps all previous evidence intact.
    """
    original = args.reassess_existing.resolve()
    destination = args.outdir.resolve()
    if original == destination:
        raise ValueError("--outdir must be different from --reassess-existing to preserve raw results")
    if not original.is_dir():
        raise FileNotFoundError(original)
    old_summary = original / "batch_summary.csv"
    if not old_summary.is_file():
        raise FileNotFoundError(f"Missing {old_summary}")
    with old_summary.open(newline="", encoding="utf-8-sig") as fh:
        old_entries = list(csv.DictReader(fh))
    destination.mkdir(parents=True, exist_ok=True)
    summary = []
    changes = Counter()
    for i, rec in enumerate(old_entries, 1):
        sid, pid = rec["score_id"], rec["performance_id"]
        old_dir = original / f"{sid}_{pid}"
        new_dir = destination / f"{sid}_{pid}"
        new_dir.mkdir(parents=True, exist_ok=True)
        try:
            with (old_dir / "decision.json").open(encoding="utf-8") as fh:
                old = json.load(fh)
            with (old_dir / "baseline_alignment.csv").open(newline="", encoding="utf-8") as fh:
                baseline_rows = list(csv.DictReader(fh))
            hmm_rows = None
            hmmpath = old_dir / "repeat_aware_alignment.csv"
            if hmmpath.is_file():
                with hmmpath.open(newline="", encoding="utf-8") as fh:
                    hmm_rows = list(csv.DictReader(fh))
            perf_count = old.get("baseline", {}).get("performance_notes")
            if perf_count is None:
                perf_count = len({r["performance_note_id"] for r in baseline_rows
                                  if r["performance_note_id"]})
            decision, chosen = decide_from_rows(
                baseline_rows, hmm_rows, int(perf_count), args,
                score_id=sid, performance_id=pid,
                expertise_level=old.get("expertise_level") or rec.get("expertise_level"),
                source=old.get("source"))
            decision["reassessed_from"] = str(old_dir)
            decision["previous_status"] = old.get("status")
            decision["previous_matcher"] = old.get("matcher")
            if old.get("warnings"):
                decision["prior_warnings"] = old["warnings"]
            if old.get("repeat_aware") and hmm_rows is None:
                decision["warnings"].append("Prior HMM statistics exist but HMM CSV was not found.")
            shutil.copy2(old_dir / "baseline_alignment.csv", new_dir / "baseline_alignment.csv")
            if hmmpath.is_file():
                shutil.copy2(hmmpath, new_dir / "repeat_aware_alignment.csv")
            write_csv(new_dir / "final_alignment.csv", chosen)
            with (new_dir / "decision.json").open("w", encoding="utf-8") as fh:
                json.dump(decision, fh, indent=2, ensure_ascii=False)
            changes[(old.get("matcher"), decision["matcher"])] += 1
            summary.append(summarize_decision(decision))
        except Exception as exc:
            print(f"ERROR reassessing {sid}/{pid}: {exc}", file=sys.stderr)
            summary.append({"score_id": sid, "performance_id": pid,
                            "expertise_level": rec.get("expertise_level"),
                            "status": "error", "matcher": "none", "reason": str(exc)})
        if i % 25 == 0 or i == len(old_entries):
            print(f"  Reassessed {i}/{len(old_entries)}", flush=True)
        write_csv(destination / "batch_summary.csv", summary, SUMMARY_FIELDS)
    print(f"\nREASSESSMENT FINISHED: {dict(Counter(r['status'] for r in summary))}")
    print(f"Old → new matcher selections: {dict(changes)}")
    print(f"Original files unchanged: {original}")
    print(f"New outputs: {destination}")
    print("WARNING: structural hypotheses and note deviations still require independent validation.")



def build_parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("metadata", type=Path, nargs="?", help="Required unless --reassess-existing is set.")
    p.add_argument("score_zip", type=Path, nargs="?")
    p.add_argument("performance_zip", type=Path, nargs="?")
    p.add_argument("--reassess-existing", type=Path, metavar="DIR",
                   help="Reassess precomputed batch without MIDIs or Parangonar; write NEW outdir.")
    p.add_argument("--score", default=None, help="Single mode: S_0632 by default. Batch: optional score filter.")
    p.add_argument("--performance", default=None, help="Single mode: P_4120 by default.")
    p.add_argument("--batch", action="store_true", help="Process all eligible source recordings in metadata.")
    p.add_argument("--pool", choices=("three", "all"), default="three",
                   help="Batch: include only scores represented in all three proficiency groups (default).")
    p.add_argument("--min-coverage", type=float, default=0.80,
                   help="Batch: minimum score_coverage (default 0.80).")
    p.add_argument("--max-items", type=int, help="Batch: optional limit for a small dry run.")
    p.add_argument("--outdir", type=Path, default=None,
                   help="Output directory (default: hybrid_alignment, or hybrid_batch_v3 in reassess mode).")
    p.add_argument("--insertion-rate-threshold", type=float, default=0.10)
    p.add_argument("--min-cluster-notes", type=int, default=30)
    p.add_argument("--min-cluster-seconds", type=float, default=5.0)
    p.add_argument("--cluster-gap-seconds", type=float, default=2.0)
    p.add_argument("--baseline-match-threshold", type=float, default=0.95,
                   help="Categorize match COVERAGE only; never used to select a matcher (default 0.95).")
    p.add_argument("--min-match-gain", type=float, default=0.05,
                   help="HMM must improve performed-note match rate by this absolute amount (default 0.05).")
    p.add_argument("--min-gain-notes", type=int, default=15,
                   help="HMM must add at least this many matches (default 15).")
    p.add_argument("--min-recovered-pitch-agreement", type=float, default=0.80,
                   help="Recovered-match pitch consistency heuristic (default 0.80).")
    p.add_argument("--min-outside-agreement", type=float, default=0.85,
                   help="Require HMM to preserve this fraction of outside score-note IDs.")
    p.add_argument("--min-outside-retention", type=float, default=0.90,
                   help="Require HMM to retain this fraction of matches outside suspect passage.")
    p.add_argument("--min-cluster-recovery", type=float, default=0.65,
                   help="Require this fraction of unmatched passage notes recovered by HMM.")
    p.add_argument("--min-recovery-rate", type=float, default=0.80, help=argparse.SUPPRESS)
    p.add_argument("--force-hmm", action="store_true", help="Run HMM for diagnosis even without sustained unmatched passage; not auto-select.")
    p.add_argument("--skip-hmm", action="store_true", help="Baseline only; lower-coverage cases receive a warning.")
    p.add_argument("--try-repeatidentifier", action="store_true",
                   help="Also run score-structure RepeatIdentifier for flagged cases (diagnostic only).")
    p.add_argument("--skip-repeatidentifier", action="store_true", help="Compatibility option; now the default.")
    # Backward compatibility with earlier pilot command. Does not determine which
    # region is suspicious; automatic detection works from real performance time.
    p.add_argument("--gap-start", type=float, help="Old pilot option; ignored by hybrid detection.")
    p.add_argument("--gap-end", type=float, help="Old pilot option; ignored by hybrid detection.")
    return p


def main():
    args = build_parser().parse_args()
    args.outdir = args.outdir or (Path("hybrid_batch_v3") if args.reassess_existing
                                 else Path("hybrid_alignment"))
    if args.batch and args.performance:
        raise SystemExit("--batch cannot be combined with --performance; use --score to filter batch.")
    if args.force_hmm and args.skip_hmm:
        raise SystemExit("--force-hmm conflicts with --skip-hmm")
    if not (0 <= args.min_coverage <= 1):
        raise SystemExit("--min-coverage must lie between 0 and 1")
    if args.max_items is not None and args.max_items < 1:
        raise SystemExit("--max-items must be positive")
    for flag in ("baseline_match_threshold", "min_match_gain", "min_recovered_pitch_agreement",
                 "min_outside_agreement", "min_outside_retention", "min_cluster_recovery"):
        val = getattr(args, flag)
        if not 0 <= val <= 1:
            raise SystemExit(f"--{flag.replace('_','-')} must lie between 0 and 1")
    if args.min_gain_notes < 1:
        raise SystemExit("--min-gain-notes must be positive")
    if args.reassess_existing:
        if args.metadata or args.score_zip or args.performance_zip:
            raise SystemExit("In --reassess-existing mode, omit metadata.csv/score.zip/performance.zip")
        reassess_existing(args)
        return
    if not all((args.metadata, args.score_zip, args.performance_zip)):
        raise SystemExit("Provide metadata.csv score.zip performance.zip (or use --reassess-existing).")
    try:
        import partitura as pt
        import parangonar as pa
        from parangonar.mismatch import RepeatIdentifier, SwitchingOuterHMMMatcher
    except ImportError as ex:
        raise SystemExit(f"Install dependencies: python -m pip install -U parangonar tqdm\n{ex}")
    records = metadata_rows(args.metadata)
    if not args.batch:
        sid = args.score or "S_0632"
        pid = args.performance or "P_4120"
        record = choose_one(records, sid, pid)
        do_alignment(record, args, pt, pa, SwitchingOuterHMMMatcher,
                     RepeatIdentifier, args.outdir)
        return
    selected, score_count = choose_batch(records, args.pool, args.min_coverage, args.score)
    if args.max_items:
        selected = selected[:args.max_items]
    print(f"Batch: {len(selected)} source recordings from {score_count} eligible scores "
          f"(pool={args.pool}, min coverage={args.min_coverage:.0%}).", flush=True)
    if not selected:
        raise SystemExit("No eligible recordings. Check score coverage/grouping/--score filter.")
    args.outdir.mkdir(parents=True, exist_ok=True)
    summary = []
    for n, rec in enumerate(selected, 1):
        sid, pid = rec["score_id"], rec["performance_id"]
        print(f"\n[{n}/{len(selected)}]", flush=True)
        try:
            decision = do_alignment(rec, args, pt, pa, SwitchingOuterHMMMatcher,
                                    RepeatIdentifier, args.outdir / f"{sid}_{pid}")
            summary.append(summarize_decision(decision))
        except Exception as exc:
            print(f"ERROR on {sid}/{pid}: {type(exc).__name__}: {exc}", file=sys.stderr)
            summary.append({"score_id": sid, "performance_id": pid,
                            "expertise_level": rec.get("expertise_level"),
                            "status": "error", "matcher": "none", "reason": str(exc)})
        write_csv(args.outdir / "batch_summary.csv", summary, SUMMARY_FIELDS)
    print(f"\nBATCH FINISHED: {dict(Counter(r['status'] for r in summary))}")
    print(f"Summary: {(args.outdir / 'batch_summary.csv').resolve()}")
    print("WARNING: Alignment coverage is not a measure of proficiency or independently verified alignment quality.")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, zipfile.BadZipFile) as exc:
        raise SystemExit(f"ERROR: {exc}") from exc
