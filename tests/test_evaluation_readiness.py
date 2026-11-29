import csv
import json

from models.evaluation_readiness import catalog, prepare, support
from models.context_training import build_context_dataset
from models.retrain import eligible_rows
from models.train import is_tier1_handled
from tests.test_feedback_training_pipeline import pair


def test_context_rules_stay_in_cause_training_but_measurement_rules_do_not():
    row = {"label": "HEWAN", "scaling_ok": True, "duration_ok": True,
           "fault_count": 2, "faulted_phases": "B", "fault_duration_ms": 68,
           "peak_fault_current_a": 19000, "reclose_successful": "False"}
    assert not is_tier1_handled(row)
    assert len(eligible_rows([row])) == 1
    anomalous = {**row, "ct_anomaly_detected": "True"}
    assert is_tier1_handled(anomalous)
    assert eligible_rows([anomalous]) == []


def test_raw_aliases_and_same_dat_do_not_create_independent_support(tmp_path):
    first_dir = tmp_path / "01012024 incident"
    second_dir = tmp_path / "02012024 copied incident"
    first_dir.mkdir()
    second_dir.mkdir()
    first = pair(first_dir)
    second = pair(second_dir)
    cfg_bytes = second.read_bytes()
    second.write_bytes(cfg_bytes.replace(cfg_bytes.split(b",")[0], b"OTHER_STATION", 1))
    # A changed CFG plus the exact same DAT still belongs to one group.
    inventory = tmp_path / "inventory.csv"
    with inventory.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["cfg_path", "label", "reclose_successful"])
        writer.writeheader()
        writer.writerows([{"cfg_path": str(first), "label": "HEWAN", "reclose_successful": "False"},
                         {"cfg_path": str(first), "label": "HEWAN", "reclose_successful": "False"},
                         {"cfg_path": str(second), "label": "HEWAN", "reclose_successful": "False"}])
    records, failures, source_rows = catalog(inventory)
    assert source_rows == 3
    assert not failures
    assert len(records) == 2
    assert len({record["event_group"] for record in records}) == 1
    selected = {r["record_fingerprint"]: {"ground_truth_confidence": "CONFIRMED",
        "reclose_correct": False, "actual_reclose_outcome": "failed"} for r in records}
    report = support(records, selected)
    assert report["context"]["restoration_outcome"]["independent_groups"]["failed"] == 1
    assert not report["context"]["restoration_outcome"]["minimum_support_met"]
    assert report["physical_cause_reviewed_groups"]["HEWAN"] == 0
    annotations = tmp_path / "annotations.jsonl"
    annotations.write_text("".join(json.dumps({"record_fingerprint": key, **value}) + "\n"
                                   for key, value in selected.items()))
    context_rows = build_context_dataset(inventory, tmp_path / "context.jsonl", annotations=annotations)
    assert len(context_rows) == 2
    assert len({row["event_group"] for row in context_rows}) == 1
    report, queue = prepare(inventory, None, tmp_path / "out", limit=10)
    assert len(queue) == 1
    assert report["labels_generated"] is False
    assert report["promotion_allowed"] is False
    draft = json.loads((tmp_path / "out/review-template.jsonl").read_text())
    assert draft["actual_cause"] is None
    assert draft["include_for_training"] is False


def test_context_review_cannot_become_a_physical_cause_label():
    records = [{"record_fingerprint": "raw", "event_group": "incident", "folder_labels": ["POHON"]}]
    selected = {"raw": {"ground_truth_confidence": "CONFIRMED", "review_scope": "recorded_context_only",
        "actual_label": "POHON", "reclose_correct": False, "actual_reclose_outcome": "failed"}}
    report = support(records, selected)
    assert report["physical_cause_reviewed_groups"]["POHON"] == 0
    assert report["folder_label_groups_provisional"]["POHON"] == 1
    assert report["context"]["restoration_outcome"]["independent_groups"]["failed"] == 1
