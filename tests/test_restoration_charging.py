from types import SimpleNamespace

import numpy as np

from core.analog_trace import Span, TraceEvent
from core.record_sequence import record_sequence


def window(return_amps, starts_dead=False):
    # Fault at 100 ms, breaker open, close at 1100 ms, record ends at 2000 ms.
    spans = [Span("load", "normal", 0, 100, 300.0, 1.0), Span("high", "sag", 100, 160, 3000.0, 0.4),
             Span("none", "dead", 160, 1100, 0.0, 0.0), Span("load", "normal", 1100, 2000, return_amps, 1.0)]
    trace = SimpleNamespace(
        cycle_ms=20.0,
        reference={"load_current": {"A": 300.0}, "starts_dead": starts_dead},
        phases={"A": spans}, summary={},
        events=[TraceEvent(1100.0, "A", "current_return", return_amps)],
    )
    return SimpleNamespace(
        fault_episodes=[{"episode_index": 0, "inception_time_ms": 100.0, "clearing_time_ms": 160.0}],
        reclose_events=[{"time": 1.1, "source": "breaker_position", "cb_open_verified": True}],
        inception_time_ms=100.0, _analog_trace=trace,
    )


PAYLOAD = {"time": list(np.arange(0, 2.0, 0.001)), "status_channels": []}


def test_load_back_after_close_is_restored_and_held():
    seq = record_sequence(PAYLOAD, window(280.0))
    assert seq["electrical_recovery"]["restoration_state"] == "load_restored"
    assert seq["held_to_record_end_ms"] is not None


def test_charging_current_only_means_far_end_not_closed():
    seq = record_sequence(PAYLOAD, window(8.0))      # ~3% of prefault load
    rec = seq["electrical_recovery"]
    assert rec["restoration_state"] == "energized_no_load"
    assert rec["charging_only_a"] == {"A": 8.0}
    assert seq["held_to_record_end_ms"] is None      # a charging line did not show the reclose held


def test_record_starting_dead_has_no_prefault_to_compare():
    seq = record_sequence(PAYLOAD, window(8.0, starts_dead=True))
    assert seq["electrical_recovery"]["restoration_state"] == "load_restored"
