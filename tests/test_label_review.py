from models.label_review import build_queue


def row(fp, label, group, reclose=""):
    return {"record_fingerprint": fp, "label": label, "event_group": group, "reclose_successful": reclose, "cfg_path": fp}


def test_queue_reasons():
    rows = [
        row("a", "PETIR", "g1"), row("b", "LAYANG", "g1"),          # split labels in one event
        row("c", "KONDUKTOR", "g2", "True"),                        # held reclose, permanent label
        row("d", "PETIR", "g3", "False"),                           # failed reclose, petir
        row("e", "PETIR", "g4"), row("f", "POHON", "g5", "True"),   # nothing to say
        row("h", "HEWAN", "g6"), row("p", "PETIR", "g7"),
    ]
    preds = {"e": {"predicted": "LAYANG", "confidence": 0.8, "p_label": 0.05},
             "h": {"predicted": "PETIR", "confidence": 0.9, "p_label": 0.01}}   # towards the majority: not queued
    queue = {q["record_fingerprint"]: q for q in build_queue(rows, preds)}
    assert queue["a"]["reasons"] == "EVENT_LABEL_SPLIT" and queue["a"]["priority"] == 1
    assert queue["c"]["reasons"] == "RECLOSE_HELD_PERMANENT_LABEL"
    assert queue["d"]["reasons"] == "RECLOSE_FAILED_TRANSIENT_LABEL" and queue["d"]["priority"] == 2
    assert queue["e"]["reasons"] == "MODEL_DISAGREES"
    assert "f" not in queue and "h" not in queue
