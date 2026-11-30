"""Resumable dataset build: the same rows as ``models.build_dataset``, in steps
that survive being stopped.

A full extraction over one UIT takes longer than a single session or shell
call allows, and a background process on a desktop may be killed. Each step
here does a bounded amount of work, writes its progress to a state folder, and
picks up where it stopped when run again.

    python -m models.dataset_pipeline enumerate --state out/ds --corpus-root "<raw_data>" [--budget 150]
    python -m models.dataset_pipeline extract   --state out/ds [--training-dir data/training] [--budget 150]
    python -m models.dataset_pipeline finalize  --state out/ds --out data/features/labeled_features_v2.csv
    python -m models.dataset_pipeline status    --state out/ds

Run ``enumerate`` once per corpus root (and repeat it until it reports all
files hashed), then ``extract`` until nothing remains, then ``finalize``.
``finalize`` writes the CSV and its ``.audit.json`` exactly as
``build_dataset`` does, so ``models.retrain`` and ``models.evaluate_dataset``
read it unchanged.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import time
from datetime import datetime, timezone
from pathlib import Path

from models.build_dataset import (
    ALL_CLASSES, FEATURE_VERSION, apply_feedback, assign_event_groups, event_group, extract_source,
    identity, pipeline_fingerprint, read_feedback, select_feedback,
)


class State:
    def __init__(self, folder: Path):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.sources_path = self.folder / "sources.json"
        self.rows_path = self.folder / "rows.jsonl"
        self.audit_path = self.folder / "audit.jsonl"

    def sources(self) -> dict:
        if self.sources_path.exists():
            return json.loads(self.sources_path.read_text(encoding="utf-8"))
        return {"roots": [], "cfgs": [], "hashed": [], "buckets": {}, "reader": pipeline_fingerprint()}

    def save_sources(self, state: dict) -> None:
        tmp = self.sources_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(state), encoding="utf-8")
        tmp.replace(self.sources_path)

    def append(self, path: Path, item: dict) -> None:
        with path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(item, default=str) + "\n")

    def read(self, path: Path) -> list[dict]:
        if not path.exists():
            return []
        return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


def enumerate_sources(state: State, corpus_root: Path, budget_s: float) -> dict:
    from batch_extract import find_labeled_cfgs

    started = time.time()
    data = state.sources()
    if data.get("reader") != pipeline_fingerprint():
        raise ValueError("Reader changed since this build started; start a new state folder")
    root = str(Path(corpus_root).resolve())
    if root not in data["roots"]:
        data["cfgs"] += [[str(p), label] for p, label in find_labeled_cfgs(Path(corpus_root))]
        data["roots"].append(root)
        state.save_sources(data)
    hashed = set(data["hashed"])
    for path, label in data["cfgs"]:
        if path in hashed:
            continue
        if time.time() - started > budget_s:
            break
        try:
            data["buckets"].setdefault(identity(Path(path)), []).append([path, label])
        except Exception as exc:  # unreadable pair: audited, not fatal
            state.append(state.audit_path, {"path": path, "reason": str(exc)[:300], "stage": "enumerate"})
        data["hashed"].append(path)
        hashed.add(path)
    state.save_sources(data)
    return {"hashed": len(data["hashed"]), "files": len(data["cfgs"]), "unique_records": len(data["buckets"]),
            "done": len(data["hashed"]) == len(data["cfgs"])}


def extract(state: State, budget_s: float, training_dir: Path | None = None) -> dict:
    started = time.time()
    data = state.sources()
    if data.get("reader") != pipeline_fingerprint():
        raise ValueError("Reader changed since this build started; start a new state folder")
    corrections, _retained = read_feedback(training_dir)
    done = {r["record_fingerprint"] for r in state.read(state.rows_path)}
    done |= {a.get("record_fingerprint") for a in state.read(state.audit_path) if a.get("record_fingerprint")}
    processed = 0
    for key, copies in data["buckets"].items():
        if key in done:
            continue
        if time.time() - started > budget_s:
            break
        path = Path(copies[0][0])
        feedback = select_feedback(corrections.get(key, []))
        try:
            labels = {label for _p, label in copies if label}
            override = feedback and (feedback.get("actual_label") or (feedback.get("cause_correct") is False and feedback.get("actual_cause")))
            if len(labels) > 1 and not override:
                raise ValueError("Conflicting folder labels for identical record")
            row = apply_feedback(extract_source(path, feedback), feedback, next(iter(labels), ""))
            if row["label"] not in ALL_CLASSES:
                raise ValueError("No verified cause label and no known folder cause")
            row.update(record_fingerprint=key, cfg_path=str(path), event_group=event_group(path),
                       aliases=json.dumps(sorted({p for p, _l in copies})), legacy_features_json="{}")
            state.append(state.rows_path, row)
        except Exception as exc:
            state.append(state.audit_path, {"path": str(path), "record_fingerprint": key,
                                            "reason": str(exc)[:300], "stage": "extract"})
        processed += 1
    remaining = len(data["buckets"]) - len(done) - processed
    return {"processed": processed, "remaining": remaining, "done": remaining == 0}


def finalize(state: State, output: Path) -> dict:
    data = state.sources()
    rows = state.read(state.rows_path)
    if not rows:
        raise ValueError("No extracted rows; run extract first")
    if data.get("reader") != pipeline_fingerprint():
        raise ValueError("Reader changed since extraction; rebuild before training")
    assign_event_groups(rows)
    fingerprint = pipeline_fingerprint()
    for row in rows:
        row["pipeline_fingerprint"] = fingerprint
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    columns = sorted({k for r in rows for k in r})
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, columns)
        writer.writeheader()
        writer.writerows(rows)
    audit = state.read(state.audit_path)
    report = {"created_at_utc": datetime.now(timezone.utc).isoformat(), "feature_version": FEATURE_VERSION,
              "source_count": len(data["cfgs"]), "unique_records": len(data["buckets"]), "rows": len(rows),
              "class_counts": {c: sum(r["label"] == c for r in rows) for c in ALL_CLASSES},
              "event_groups": len({r["event_group"] for r in rows}), "excluded": audit}
    output.with_suffix(".audit.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return {k: v for k, v in report.items() if k != "excluded"} | {"excluded": len(audit)}


def status(state: State) -> dict:
    data = state.sources()
    rows, audit = state.read(state.rows_path), state.read(state.audit_path)
    return {"roots": data["roots"], "files": len(data["cfgs"]), "hashed": len(data["hashed"]),
            "unique_records": len(data["buckets"]), "rows": len(rows), "excluded": len(audit),
            "reader_current": data.get("reader") == pipeline_fingerprint()}


def main(argv=None):
    logging.getLogger().setLevel(logging.ERROR)
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=["enumerate", "extract", "finalize", "status"])
    parser.add_argument("--state", type=Path, required=True)
    parser.add_argument("--corpus-root", type=Path)
    parser.add_argument("--training-dir", type=Path)
    parser.add_argument("--out", type=Path, default=Path("data/features/labeled_features_v2.csv"))
    parser.add_argument("--budget", type=float, default=150.0, help="seconds of work per call")
    args = parser.parse_args(argv)
    state = State(args.state)
    if args.step == "enumerate":
        if not args.corpus_root:
            parser.error("enumerate needs --corpus-root")
        result = enumerate_sources(state, args.corpus_root, args.budget)
    elif args.step == "extract":
        result = extract(state, args.budget, args.training_dir)
    elif args.step == "finalize":
        result = finalize(state, args.out)
    else:
        result = status(state)
    print(json.dumps(result, indent=1), flush=True)
    return result


if __name__ == "__main__":
    main()
