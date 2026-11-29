import numpy as np

from core.event_analysis import build_event_window
from webapp.api.ml_predict import extract_ml_features, run_ml_prediction
from webapp.api.record_analysis import build_record_analysis


def full_reclose_refault_payload():
    sr, duration = 1200, 2.8
    time = np.arange(int(sr * duration)) / sr
    analog = []
    for phase, angle in zip("ABC", (0, -2 * np.pi / 3, 2 * np.pi / 3)):
        current = 200 * np.sin(2 * np.pi * 50 * time + angle)
        voltage = 120000 * np.sin(2 * np.pi * 50 * time + angle)
        if phase == "B":
            first = (time >= 0.5) & (time < 0.57)
            second = (time >= 1.6) & (time < 1.67)
            current[first | second] *= 40
            voltage[first | second] *= 0.4
            current[(time >= 0.57) & (time < 1.6)] = 0
            voltage[(time >= 0.57) & (time < 1.6)] = 0
        current[time >= 1.67] = 0
        voltage[time >= 1.67] = 0
        for prefix, samples, unit, measurement in (("I", current, "A", "current"), ("V", voltage, "V", "voltage")):
            analog.append({"name": prefix + phase, "canonical_name": prefix + phase, "phase": phase,
                           "unit": unit, "measurement": measurement, "samples": samples.tolist()})
    def pulse(start, end):
        return ((time >= start) & (time < end)).astype(int).tolist()
    b = np.ones(len(time), dtype=int)
    b[(time >= 0.55) & (time < 1.6)] = 0
    b[time >= 1.65] = 0
    statuses = [
        {"name": "DIST Trip B", "samples": pulse(0.51, 0.585)},
        {"name": "Any Trip", "samples": (np.array(pulse(0.51, 0.59)) | np.array(pulse(1.61, 1.69))).tolist()},
        {"name": "CB Aux B (52-A)", "samples": b.tolist()},
        {"name": "A/R Close", "samples": pulse(1.5, 1.61)},
        {"name": "Any Pole Dead", "samples": (np.array(pulse(0.552, 1.6)) | np.array(pulse(1.65, duration))).tolist()},
        {"name": "SOTF/TOR Trip", "samples": pulse(1.61, 1.69)},
    ]
    return {"station_name": "TEST", "frequency": 50, "time": time.tolist(),
            "analog_channels": analog, "status_channels": statuses}


def test_one_record_preserves_two_episodes_and_sotf_after_reclose():
    payload = full_reclose_refault_payload()
    window = build_event_window(payload)
    features = extract_ml_features(payload)
    analysis = build_record_analysis("whole-record", payload)
    assert 40 < window.fault_duration_ms < 100  # excludes ~1 s dead time and the later fault
    assert len(window.fault_episodes) == 2
    assert features["fault_count"] == 2
    assert features["reclose_successful"] is False
    assert features["digital_ar_dead_time_ms"] == 947.5
    assert window.sequence["mechanical_close_confirmed"] is True
    assert window.sequence["restoration_outcome"] == "failed"
    assert window.sequence["sotf_after_reclose"] is True
    assert window.sequence["refault_after_reclose"] is True
    assert len(analysis.fault_episodes) == 2
    assert analysis.protection_interpretation["event_class"] == "RECLOSE_REFAULT_SOTF"
    row = next(c for c in analysis.reasoning["conclusions"] if c["key"] == "trip_reclose")
    assert "SOTF/TOR" in row["title"]
    assert row["value"]["sequence"]["restoration_outcome"] == "failed"
    result = run_ml_prediction(payload)
    assert result["fault_type"] == "permanent"
    assert any("SOTF/TOR" in e["text"] for e in result["evidence"])


def _command_only(payload):
    payload["status_channels"] = [ch for ch in payload["status_channels"] if ch["name"] in {"DIST Trip B", "A/R Close"}]
    return payload


def test_reclose_command_without_a_close_does_not_confirm_closure():
    """An AR close command is not a closed breaker: with no contact coming
    back and phase B still dead after the command, nothing confirms a close."""
    payload = _command_only(full_reclose_refault_payload())
    time = np.asarray(payload["time"])
    for ch in payload["analog_channels"]:
        if ch["phase"] == "B":
            ch["samples"] = np.where(time >= 1.6, 0.0, ch["samples"]).tolist()
    window = build_event_window(payload)
    assert not window.sequence.get("mechanical_close_confirmed")
    assert not window.sequence.get("sotf_after_reclose")
    assert window.open_at_end_phases == ["B"]


def test_current_through_the_pole_again_confirms_the_close_without_contacts():
    """The same command, and phase B carrying current again after its 1 s dead
    time: the pole closed — onto the fault. A record without breaker contacts
    (an external DFR) shows a single-pole reclose this way."""
    window = build_event_window(_command_only(full_reclose_refault_payload()))
    assert window.sequence["mechanical_close_confirmed"] is True
    assert window.sequence["restoration_outcome"] == "failed"
    close = window.reclose_events[-1]
    assert close["source"] == "waveform_phase" and close["phases"] == ["B"] and close["single_pole"] is True
    assert close["success"] is False
    assert abs(close["command_time"] - 1.5) < 0.01
    assert 950 < close["dead_time_ms"] < 1100



def test_reclose_success_requires_configured_and_observed_reclaim(monkeypatch):
    monkeypatch.delenv("TFA_AR_RECLAIM_TIME_MS", raising=False)
    payload = full_reclose_refault_payload()
    time = np.asarray(payload["time"])
    for ch in payload["status_channels"]:
        if ch["name"] == "CB Aux B (52-A)":
            ch["samples"] = [1 if at >= 1.6 else value for at, value in zip(time, ch["samples"])]
        elif ch["name"] != "A/R Close":
            ch["samples"] = [0 if at >= 1.6 else value for at, value in zip(time, ch["samples"])]
    # Isolate the contact state machine from a synthetic analog refault.
    from core.record_sequence import record_sequence

    window = build_event_window(full_reclose_refault_payload())
    window.fault_episodes = window.fault_episodes[:1]
    window.reclose_events[0]["reopen_time_ms"] = None
    assert record_sequence(payload, window)["restoration_outcome"] == "unknown"
    payload["ar_reclaim_time_ms"] = 1500
    assert record_sequence(payload, window)["restoration_outcome"] == "unknown"
    payload["ar_reclaim_time_ms"] = 1000
    assert record_sequence(payload, window)["restoration_outcome"] == "successful"
    payload["status_channels"].append({"name": "Any Trip", "samples": (time >= 2.3).astype(int).tolist()})
    assert record_sequence(payload, window)["restoration_outcome"] == "failed"


def test_rawalo_soe_command_dead_time_and_separate_lockout():
    from core.event_analysis import EventWindow
    from core.record_sequence import record_sequence

    time_ms = np.array([0, 39.94, 1001.73, 1089.92, 1101.57, 1141.50, 1143.17, 1200])
    payload = {"time": (time_ms / 1000).tolist(), "status_channels": [
        {"name": "Any Pole Dead", "samples": [0, 1, 1, 0, 0, 1, 1, 1]},
        {"name": "A/R Close", "samples": [0, 0, 1, 1, 0, 0, 0, 0]},
        {"name": "SOTF/TOR Trip", "samples": [0, 0, 0, 0, 1, 1, 1, 1]},
        {"name": "All Pole Dead", "samples": [0, 0, 0, 0, 0, 0, 1, 1]},
    ]}
    window = EventWindow(0, 0, 0, 0, None, None, None, "test", 1.0,
                         reclose_events=[{"source": "breaker_position", "time": 1.08992}])
    attempt = record_sequence(payload, window)["reclose_attempts"][0]
    assert attempt["outcome"] == "failed"
    assert attempt["dead_time_ms"] == 961.79
    assert np.isclose(attempt["failure_ms"], 1101.57)
    assert np.isclose(attempt["all_pole_dead_ms"], 1143.17)
    assert attempt["lockout_ms"] is None


def test_sotf_enable_is_not_a_sotf_trip():
    payload = full_reclose_refault_payload()
    for ch in payload["status_channels"]:
        if ch["name"] == "SOTF/TOR Trip":
            ch["name"] = "SOTF Enable"
    assert build_event_window(payload).sequence["sotf_after_reclose"] is False


def test_complete_and_partitioned_incident_keep_same_sotf_context():
    from models.context_capture_comparison import compare
    result = compare(full_reclose_refault_payload(), [1.2, 1.55])
    for view in (result["complete"], result["partitioned"]):
        interpretation = view["interpretation"]
        assert interpretation["event_class"] == "RECLOSE_REFAULT_SOTF"
        assert interpretation["fault_episode_count"] == 2
        assert interpretation["restoration_outcome"] == "failed"
    assert result["purpose"] == "regression_only_not_training_samples"
    assert len([e for e in result["complete"]["timeline"] if e["event_type"] == "FAULT_INCEPTION"]) == 2
    assert not any(e["event_type"] == "FAULT_INCEPTION" and e["relative_record_ms"] == 0
                   for e in result["partitioned"]["timeline"])
