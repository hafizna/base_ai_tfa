"""A review queue of labels worth a second look.

Folder labels come from the unit's incident report. They are usually right,
but a label can sit on a record that does not show that cause: a copy filed
under the wrong event, a cause written before the patrol, a record of the
other circuit. This lists the records where the evidence argues with the
label, each with the reason, for a protection engineer to confirm or
correct. Nothing is changed here; corrections go back through the feedback
archive that ``build_dataset`` reads.

Reasons:

- ``EVENT_LABEL_SPLIT``: records of one event carry different labels.
- ``RECLOSE_HELD_PERMANENT_LABEL``: the reclose held (load back, no refault)
  but the label is a cause that does not clear itself (KONDUKTOR, PERALATAN).
- ``RECLOSE_FAILED_TRANSIENT_LABEL``: the reclose failed but the label is
  PETIR. Lightning can damage an insulator, so this is a question, not an
  error.
- ``MODEL_DISAGREES``: out-of-fold, the model gives the label less than
  ``--max-p-label`` while it is fairly sure (``--min-confidence``) of another
  class. Needs ``--predictions`` from ``models.evaluate_dataset``. A
  disagreement towards the majority class (PETIR) is left out: a weak model
  leans to the class it saw most, which says nothing about the label.

    python -m models.label_review --dataset data/features/labeled_features_v2.csv \\
        --predictions out/oof.csv --out out/label_review.csv
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

PERMANENT = {"KONDUKTOR", "PERALATAN"}
TRANSIENT_ONLY = {"PETIR"}
COLUMNS = ["priority", "reasons", "label", "model_predicted", "model_confidence", "model_p_label",
           "reclose_successful", "event_group", "record_fingerprint", "cfg_path",
           "label_benar (diisi)", "catatan (diisi)"]


def _truthy(value) -> bool | None:
    text = str(value).strip().lower()
    if text in {"true", "1", "1.0"}:
        return True
    if text in {"false", "0", "0.0"}:
        return False
    return None


def build_queue(rows: list[dict], predictions: dict[str, dict] | None = None,
                min_confidence: float = 0.6, max_p_label: float = 0.15) -> list[dict]:
    by_group = defaultdict(set)
    counts = defaultdict(int)
    for row in rows:
        by_group[row["event_group"]].add(row["label"])
        counts[row["label"]] += 1
    majority = max(counts, key=counts.get) if counts else None
    queue = []
    for row in rows:
        reasons = []
        if len(by_group[row["event_group"]]) > 1:
            reasons.append("EVENT_LABEL_SPLIT")
        held = _truthy(row.get("reclose_successful"))
        if held is True and row["label"] in PERMANENT:
            reasons.append("RECLOSE_HELD_PERMANENT_LABEL")
        if held is False and row["label"] in TRANSIENT_ONLY:
            reasons.append("RECLOSE_FAILED_TRANSIENT_LABEL")
        pred = (predictions or {}).get(row["record_fingerprint"])
        if pred and pred["predicted"] != row["label"] and pred["predicted"] != majority and float(pred["confidence"]) >= min_confidence \
                and float(pred["p_label"]) <= max_p_label:
            reasons.append("MODEL_DISAGREES")
        if not reasons:
            continue
        priority = 1 if {"EVENT_LABEL_SPLIT", "RECLOSE_HELD_PERMANENT_LABEL"} & set(reasons) else 2
        if len(reasons) > 1:
            priority = 1
        queue.append({
            "priority": priority, "reasons": ", ".join(reasons), "label": row["label"],
            "model_predicted": (pred or {}).get("predicted", ""), "model_confidence": (pred or {}).get("confidence", ""),
            "model_p_label": (pred or {}).get("p_label", ""), "reclose_successful": row.get("reclose_successful", ""),
            "event_group": row["event_group"], "record_fingerprint": row["record_fingerprint"],
            "cfg_path": row.get("cfg_path", ""), "label_benar (diisi)": "", "catatan (diisi)": "",
        })
    queue.sort(key=lambda q: (q["priority"], q["event_group"], q["record_fingerprint"]))
    return queue


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", type=Path, default=Path("data/features/labeled_features_v2.csv"))
    parser.add_argument("--predictions", type=Path)
    parser.add_argument("--out", type=Path, default=Path("out/label_review.csv"))
    parser.add_argument("--min-confidence", type=float, default=0.6)
    parser.add_argument("--max-p-label", type=float, default=0.15)
    args = parser.parse_args(argv)
    rows = list(csv.DictReader(args.dataset.open(encoding="utf-8-sig", newline="")))
    predictions = None
    if args.predictions:
        predictions = {p["record_fingerprint"]: p for p in csv.DictReader(args.predictions.open(encoding="utf-8-sig"))}
    queue = build_queue(rows, predictions, args.min_confidence, args.max_p_label)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, COLUMNS)
        writer.writeheader()
        writer.writerows(queue)
    counts = defaultdict(int)
    for q in queue:
        for reason in q["reasons"].split(", "):
            counts[reason] += 1
    summary = {"rows": len(rows), "queued": len(queue), "priority_1": sum(q["priority"] == 1 for q in queue),
               "by_reason": dict(counts)}
    print(json.dumps(summary, indent=1), flush=True)
    return summary


if __name__ == "__main__":
    main()
