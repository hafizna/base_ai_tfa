"""Audit independent support and prepare an evidence-review queue, never labels.

Legacy columns/folder labels select candidates only. This command does not
train, promote, upload raw, or modify annotations. Review evidence is optional
and is recomputed through the live reader.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

from models.build_dataset import assign_event_groups, identity, pipeline_fingerprint, select_feedback
from models.context_training import reviewed_targets
from models.train import ALL_CLASSES, is_tier1_handled

EXPECTED_CONTEXT = {
    "restoration_outcome": ["failed", "successful"],
    "sequence_class": ["RECLOSE_REFAULT_SOTF", "RECLOSE_SUCCESSFUL"],
    "scheme": ["POTT", "PUTT"],
    "episode_count": ["1", "2"],
    "sotf_after_reclose": ["False", "True"],
}


def catalog(inventory):
    """Resolve raw identity/aliases before counting any independent groups."""
    buckets, excluded, path_keys = {}, [], {}
    with Path(inventory).open(encoding="utf-8-sig", newline="") as handle:
        source_rows = list(csv.DictReader(handle))
    for row in source_rows:
        path = Path(row["cfg_path"])
        try:
            if str(path) not in path_keys:
                path_keys[str(path)] = identity(path)
            key = path_keys[str(path)]
        except (OSError, ValueError) as exc:
            excluded.append({"cfg_path": str(path), "reason": str(exc)})
            continue
        bucket = buckets.setdefault(key, {"record_fingerprint": key, "cfg_path": str(path),
            "aliases": [], "folder_labels": [], "legacy_rows": []})
        bucket["aliases"].append(str(path))
        bucket["folder_labels"].append(row.get("label", ""))
        bucket["legacy_rows"].append(row)
    records = list(buckets.values())
    for record in records:
        record["aliases"] = json.dumps(sorted(set(record["aliases"])))
        record["folder_labels"] = sorted(set(record["folder_labels"]) & set(ALL_CLASSES))
    assign_event_groups(records)  # joins incident aliases and identical DAT bytes
    return records, excluded, len(source_rows)


def annotations_by_record(path):
    buckets = defaultdict(list)
    if path and Path(path).exists():
        for line in Path(path).read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                buckets[row["record_fingerprint"]].append(row)
    return {key: select_feedback(rows) for key, rows in buckets.items()}


def support(records, selected):
    context, causes, provisional = defaultdict(lambda: defaultdict(set)), defaultdict(set), defaultdict(set)
    reviewed = set()
    for record in records:
        key, group = record["record_fingerprint"], record["event_group"]
        annotation = selected.get(key)
        if annotation and annotation.get("include_for_training") is False:
            continue
        targets = reviewed_targets(annotation or {})
        if targets:
            reviewed.add(key)
        for task, label in targets.items():
            context[task][str(label)].add(group)
        if len(record["folder_labels"]) == 1:
            provisional[record["folder_labels"][0]].add(group)
        if annotation and annotation.get("review_scope") != "recorded_context_only":
            cause = annotation.get("actual_cause") if annotation.get("cause_correct") is False else annotation.get("actual_label")
            if cause in ALL_CLASSES and annotation.get("ground_truth_confidence") in {"CONFIRMED", "PROBABLE"}:
                causes[cause].add(group)
    context_report = {}
    for task in sorted(set(EXPECTED_CONTEXT) | set(context)):
        labels = sorted(set(EXPECTED_CONTEXT.get(task, [])) | set(context[task]))
        counts = {label: len(context[task][label]) for label in labels}
        context_report[task] = {"independent_groups": counts,
            "additional_groups_for_minimum": {label: max(0, 2 - count) for label, count in counts.items()},
            "minimum_support_met": len(labels) >= 2 and all(count >= 2 for count in counts.values()),
            "note": "Two groups is a feasibility floor, not proof of valid folds or promotion."}
    return {"reviewed_context_records": len(reviewed), "context": context_report,
        "physical_cause_reviewed_groups": {cause: len(causes[cause]) for cause in ALL_CLASSES},
        "folder_label_groups_provisional": {cause: len(provisional[cause]) for cause in ALL_CLASSES}}


def candidate_reasons(record, selected, coverage):
    annotation = selected.get(record["record_fingerprint"])
    if annotation and annotation.get("include_for_training") is False:
        return [], 0
    targets = reviewed_targets(annotation or {})
    hints = record["legacy_rows"]
    reasons, score = [], 0
    reviewed_group_tasks = coverage.get(record["event_group"], set())
    if "restoration_outcome" not in targets and "restoration_outcome" not in reviewed_group_tasks and any(str(r.get("reclose_successful")).lower() == "false" for r in hints):
        reasons.append("legacy_failed_reclose_hint_not_ground_truth")
        score += 100
    if "scheme" not in targets and "scheme" not in reviewed_group_tasks and any(str(r.get("teleprotection_rx")).lower() == "true" for r in hints):
        reasons.append("review_distance_send_receive_trip_and_pilot_mapping")
        score += 70
    if len(record["folder_labels"]) != 1:
        reasons.append("conflicting_or_missing_folder_cause")
        score += 40
    elif record["folder_labels"][0] == "PERALATAN":
        reasons.append("sparse_equipment_folder_label_requires_field_evidence")
        score += 90
    elif record["folder_labels"][0] == "POHON":
        reasons.append("vegetation_folder_label_requires_field_evidence")
        score += 50
    if any(float(r.get("fault_count") or 0) > 1 for r in hints):
        reasons.append("compare_waveform_episodes_not_only_reclose_outcome")
        score += 20
    return reasons, score


def prepare(inventory, annotations, output_dir, limit=20, with_evidence=False):
    if limit < 1:
        raise ValueError("limit must be positive")
    reader_sha = pipeline_fingerprint()
    records, excluded, source_count = catalog(inventory)
    selected = annotations_by_record(annotations)
    counts = support(records, selected)
    coverage = defaultdict(set)
    for record in records:
        annotation = selected.get(record["record_fingerprint"]) or {}
        if annotation.get("include_for_training") is not False:
            coverage[record["event_group"]].update(reviewed_targets(annotation))
    ranked = []
    for record in records:
        reasons, score = candidate_reasons(record, selected, coverage)
        if not reasons:
            continue
        ranked.append({"record_fingerprint": record["record_fingerprint"], "event_group": record["event_group"],
            "cfg_path": record["cfg_path"], "priority": score, "review_reasons": reasons,
            "folder_labels_provisional": record["folder_labels"], "ground_truth_status": "PENDING_TARGET_REVIEW",
            "existing_reviewed_targets": reviewed_targets(selected.get(record["record_fingerprint"]) or {}),
            "legacy_quality_pass": any(str(r.get("scaling_ok")).lower() == "true" and str(r.get("duration_ok")).lower() == "true"
                                       and not is_tier1_handled(r) for r in record["legacy_rows"]),
            "readability_verified": False})
    ranked.sort(key=lambda row: (-row["priority"], row["event_group"], row["record_fingerprint"]))
    queue, seen_groups = [], set()
    evidence_failures = []
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    evidence_path = output_dir / "review-evidence.jsonl"
    with evidence_path.open("w", encoding="utf-8") as output:
        for candidate in ranked:
            if candidate["event_group"] in seen_groups:
                continue
            if with_evidence:
                from models.review_context_cases import review
                try:
                    evidence = review(Path(candidate["cfg_path"]))
                    output.write(json.dumps(evidence, ensure_ascii=False) + "\n")
                    output.flush()
                    candidate["readability_verified"] = True
                except Exception as exc:
                    evidence_failures.append({"record_fingerprint": candidate["record_fingerprint"], "reason": str(exc)})
                    continue  # another capture in this group may be readable
            seen_groups.add(candidate["event_group"])
            queue.append(candidate)
            print(f"Prepared {len(queue)}/{limit}: priority={candidate['priority']} readable={candidate['readability_verified']}", flush=True)
            if len(queue) >= limit:
                break
    if pipeline_fingerprint() != reader_sha:
        raise ValueError("Reader changed during review preparation; rerun")
    report = {"created_at_utc": datetime.now(timezone.utc).isoformat(), "pipeline_fingerprint": reader_sha,
        "source_rows": source_count, "unique_raw_records": len(records),
        "independent_event_groups": len({r["event_group"] for r in records}),
        **counts, "review_queue_records": len(queue), "promotion_allowed": False,
        "labels_generated": False, "candidate_hints_are_ground_truth": False,
        "annotation_scope": "local annotation file only; no production feedback archive loaded",
        "grouping_method": "incident path aliases plus identical DAT bytes",
        "missing_raw": excluded, "evidence_failures": evidence_failures}
    (output_dir / "readiness.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    (output_dir / "review-queue.json").write_text(json.dumps(queue, indent=2, ensure_ascii=False), encoding="utf-8")
    templates = [{"record_fingerprint": row["record_fingerprint"], "event_group": row["event_group"],
        "include_for_training": False, "ground_truth_confidence": "UNKNOWN", "ground_truth_source": [],
        "actual_reclose_outcome": None, "actual_episode_count": None, "actual_scheme": None,
        "actual_cause": None, "episode_reviews": [], "notes": "Draft only: cite evidence for each reviewed target before inclusion."}
        for row in queue]
    (output_dir / "review-template.jsonl").write_text("".join(json.dumps(row) + "\n" for row in templates), encoding="utf-8")
    with (output_dir / "review-queue.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(queue[0]) if queue else ["record_fingerprint", "event_group", "cfg_path"])
        writer.writeheader()
        writer.writerows({**row, "review_reasons": "; ".join(row["review_reasons"]),
                          "existing_reviewed_targets": json.dumps(row["existing_reviewed_targets"]),
                          "folder_labels_provisional": "; ".join(row["folder_labels_provisional"])} for row in queue)
    return report, queue


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory", type=Path, default=Path("data/features/labeled_features.csv"))
    parser.add_argument("--annotations", type=Path, default=Path("config/context_annotations.jsonl"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/training-runs/episode-evaluation"))
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--with-evidence", action="store_true")
    args = parser.parse_args()
    report, _ = prepare(args.inventory, args.annotations, args.output_dir, args.limit, args.with_evidence)
    print(json.dumps({key: value for key, value in report.items() if key not in {"missing_raw", "evidence_failures"}}, indent=2))


if __name__ == "__main__":
    main()
