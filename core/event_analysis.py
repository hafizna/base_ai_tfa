"""Canonical single-record event window — Stage 0.

Single source of truth for "when did the fault start/clear on this COMTRADE
record?". Every consumer (SOE, locus events, electrical parameters, feature
extraction / AI inference, waveform display, report generation) must derive
its inception/clearing timing from the :class:`EventWindow` produced here
instead of recomputing its own threshold-based detector.

This module operates on the stored COMTRADE *payload* dict (the JSON shape
produced by ``webapp/api/routers/upload.py``), the same convention used by
``webapp/api/fault_detection.py`` — so it can be called directly by any
webapp router without re-parsing files. Internally it reuses
``core.fault_detector.detect_fault``, which already implements status-channel
and waveform-based inception/clearing/reclose detection; this module does not
re-implement that logic, it adapts the payload into the shape
``fault_detector`` expects and translates the result into the canonical
schema.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

import numpy as np

from .fault_detector import FaultEvent, detect_fault
from .fault_detector import _breaker_position_reclose, _normalize_fault_phase_list


@dataclass
class EventWindow:
    """Canonical fault timing for one COMTRADE record."""

    record_start_ms: float
    trigger_time_ms: Optional[float]
    inception_idx: Optional[int]
    inception_time_ms: Optional[float]
    clearing_idx: Optional[int]
    clearing_time_ms: Optional[float]
    fault_duration_ms: Optional[float]
    method: str                      # detection_method from FaultEvent, or "trigger_fallback" / "no_fault" / "insufficient_data"
    confidence: float                # 0-1
    faulted_phases: list[str] = field(default_factory=list)
    reclose_events: list[dict] = field(default_factory=list)
    # Phases still open when the record ended: the dead time outlasted it.
    open_at_end_phases: list[str] = field(default_factory=list)
    fault_episodes: list[dict] = field(default_factory=list)
    sequence: dict = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    _analog_trace: Any = field(default=None, repr=False, compare=False)

    @property
    def timing_source(self) -> str:
        """Provenance label for UI/report consumption."""
        return self.method

    def to_dict(self) -> dict[str, Any]:
        return {
            "record_start_ms": self.record_start_ms,
            "trigger_time_ms": self.trigger_time_ms,
            "inception_idx": self.inception_idx,
            "inception_time_ms": self.inception_time_ms,
            "clearing_idx": self.clearing_idx,
            "clearing_time_ms": self.clearing_time_ms,
            "fault_duration_ms": self.fault_duration_ms,
            "method": self.method,
            "timing_source": self.method,
            "confidence": self.confidence,
            "faulted_phases": self.faulted_phases,
            "reclose_events": self.reclose_events,
            "open_at_end_phases": self.open_at_end_phases,
            "fault_episodes": self.fault_episodes,
            "sequence": self.sequence,
            "warnings": self.warnings,
        }


class _ShimChannel:
    """Adapts a payload channel dict to the attribute shape fault_detector expects."""

    __slots__ = ("id", "name", "canonical_name", "unit", "phase", "measurement", "samples")

    def __init__(self, ch: dict):
        self.id = ch.get("id", "")
        self.name = ch.get("name", "") or ""
        self.canonical_name = ch.get("canonical_name", "") or ""
        self.unit = ch.get("unit", "") or ""
        self.phase = ch.get("phase")
        self.measurement = ch.get("measurement", "") or ""
        self.samples = np.asarray(ch.get("samples") or [], dtype=float)


class _ShimStatusChannel:
    __slots__ = ("id", "name", "samples")

    def __init__(self, ch: dict):
        self.id = ch.get("id", "")
        self.name = ch.get("name", "") or ""
        self.samples = np.asarray(ch.get("samples") or [], dtype=int)


class _ShimRecord:
    """Minimal adapter so core.fault_detector.detect_fault can run on a payload dict."""

    __slots__ = ("analog_channels", "status_channels", "time")

    def __init__(self, payload: dict):
        self.analog_channels = [_ShimChannel(c) for c in payload.get("analog_channels", [])]
        self.status_channels = [_ShimStatusChannel(c) for c in payload.get("status_channels", [])]
        self.time = np.asarray(payload.get("time") or [], dtype=float)


def _insufficient_data_window(payload: dict, warnings: list[str]) -> EventWindow:
    trigger_s = payload.get("trigger_offset_s", payload.get("trigger_time", 0.0)) or 0.0
    return EventWindow(
        record_start_ms=0.0,
        trigger_time_ms=float(trigger_s) * 1000.0 if trigger_s else None,
        inception_idx=None,
        inception_time_ms=None,
        clearing_idx=None,
        clearing_time_ms=None,
        fault_duration_ms=None,
        method="insufficient_data",
        confidence=0.0,
        faulted_phases=[],
        reclose_events=[],
        warnings=warnings,
    )


def build_event_window(payload: dict) -> EventWindow:
    """Compute the canonical :class:`EventWindow` for a stored COMTRADE payload.

    This is the ONLY place in the webapp that should call
    ``core.fault_detector.detect_fault``. All endpoints needing inception,
    clearing, duration, faulted phases, or reclose events must go through
    this function (directly or via the cached :class:`RecordAnalysis`).
    """
    time = np.asarray(payload.get("time") or [], dtype=float)
    warnings: list[str] = list(payload.get("warnings") or [])

    if len(time) < 4:
        warnings.append("Recording too short to determine a fault window")
        return _insufficient_data_window(payload, warnings)

    record_start_ms = float(time[0]) * 1000.0
    trigger_s = payload.get("trigger_offset_s", payload.get("trigger_time", 0.0)) or 0.0
    trigger_time_ms = float(trigger_s) * 1000.0

    has_voltage = any(
        (c.get("measurement") == "voltage") for c in payload.get("analog_channels", [])
    )
    has_current = any(
        (c.get("measurement") == "current") for c in payload.get("analog_channels", [])
    )
    has_digital = len(payload.get("status_channels", [])) > 0

    if not has_voltage:
        warnings.append("No voltage channels present - timing/impedance evidence is current-only")
    if not has_current:
        warnings.append("No current channels present - cannot detect fault from waveform evidence")
    if not has_digital:
        warnings.append("No digital/status channels present - timing relies on waveform evidence only")

    shim = _ShimRecord(payload)

    try:
        fault: Optional[FaultEvent] = detect_fault(shim)
    except Exception as exc:  # pragma: no cover - defensive; detector must not crash the endpoint
        warnings.append(f"Fault window detection failed: {exc}")
        fault = None

    if fault is None:
        # No evidence of a fault at all — this is a legitimate outcome (no-fault
        # trigger), not an error. Do not fabricate an inception time; fall back
        # to CFG trigger time only, clearly labeled as a fallback.
        warnings.append("No fault evidence found in this recording (no-fault or undetectable)")
        return EventWindow(
            record_start_ms=record_start_ms,
            trigger_time_ms=trigger_time_ms if trigger_time_ms else None,
            inception_idx=None,
            inception_time_ms=None,
            clearing_idx=None,
            clearing_time_ms=None,
            fault_duration_ms=None,
            method="trigger_fallback" if trigger_time_ms else "no_fault_evidence",
            confidence=0.0,
            faulted_phases=[],
            reclose_events=[],
            warnings=warnings,
        )

    inception_time_ms = float(fault.inception_time) * 1000.0 if fault.inception_time is not None else None
    clearing_time_ms = (
        float(fault.clearing_time) * 1000.0 if fault.clearing_time is not None else None
    )
    duration_ms = fault.duration_ms if fault.duration_ms else (
        None if clearing_time_ms is None else max(0.0, clearing_time_ms - (inception_time_ms or 0.0))
    )
    if fault.detection_method == "dead_time_recording":
        warnings.append(
            "Recording started during CB dead time - fault preceded this file; "
            "clearing time and duration are not measurable from this record"
        )
    if fault.duration_ms == 0.0 and fault.clearing_idx is None:
        warnings.append("Fault clearing evidence not available - duration left unset rather than guessed")

    contact_events = _breaker_position_reclose(shim, int(fault.inception_idx or 0), [])
    result = EventWindow(
        record_start_ms=record_start_ms,
        trigger_time_ms=trigger_time_ms if trigger_time_ms else None,
        inception_idx=int(fault.inception_idx) if fault.inception_idx is not None else None,
        inception_time_ms=inception_time_ms,
        clearing_idx=int(fault.clearing_idx) if fault.clearing_idx is not None else None,
        clearing_time_ms=clearing_time_ms,
        fault_duration_ms=duration_ms,
        method=fault.detection_method,
        confidence=float(fault.confidence),
        faulted_phases=_normalize_fault_phase_list(fault.faulted_phases),
        reclose_events=contact_events or list(fault.reclose_events or []),
        open_at_end_phases=list(getattr(fault, "open_at_end_phases", None) or []),
        warnings=warnings,
    )
    if result.method != "dead_time_recording" and result.inception_time_ms is not None:
        result.fault_episodes.append({
            "episode_index": 0, "inception_time_ms": result.inception_time_ms,
            "clearing_time_ms": result.clearing_time_ms, "fault_duration_ms": result.fault_duration_ms,
            "faulted_phases": result.faulted_phases, "detection_method": result.method,
            "confidence": result.confidence, "reclose_events": result.reclose_events,
        })
    _append_recurrent_episodes(payload, result, time)
    from .record_sequence import record_sequence
    result.sequence = record_sequence(payload, result)
    for event in result.reclose_events:
        at = float(event["time"]) * 1000
        attempt = next((a for a in result.sequence["reclose_attempts"]
                        if at in (a["command_ms"], a["contact_close_ms"], a["observed_return_ms"], a["lockout_ms"])), None)
        sequence_success = {"successful": True, "failed": False}.get(attempt["outcome"]) if attempt else None
        # The sequence decides when it can. A waveform pole close keeps its own
        # reading (#48) where the sequence has no contact or command to time it.
        keep_own = event.get("source") == "waveform_phase"
        event["success"] = sequence_success if sequence_success is not None or not keep_own else event.get("success")
        sequence_dead = attempt["dead_time_ms"] if attempt else None
        event["dead_time_ms"] = sequence_dead if sequence_dead is not None or not keep_own else event.get("dead_time_ms")
    return result


def _append_recurrent_episodes(payload: dict, result: EventWindow, time: np.ndarray):
    from .status_signals import is_protection_operate
    from .analog_trace import trace_payload
    from .line_selection import scope_payload

    closes = [e["time"] * 1000 for e in result.reclose_events
              if e.get("time") is not None and e.get("cb_open_verified") is not False]
    cutoff = (result.clearing_time_ms or result.inception_time_ms or result.record_start_ms) + 20
    trip_times = sorted({float(time[idx]) * 1000 for ch in payload.get("status_channels", [])
        if is_protection_operate(str(ch.get("name", "")))
        for idx in np.flatnonzero(np.diff(np.asarray(ch.get("samples", []), dtype=int)) > 0) + 1
        if idx < len(time) and float(time[idx]) * 1000 > cutoff})
    if not closes and not trip_times:
        return
    trace = trace_payload(scope_payload(payload))
    result._analog_trace = trace
    if not trace:
        return
    partial_start = result.method == "dead_time_recording"
    if partial_start and trace.summary.get("starts_dead"):
        return  # no healthy waveform reference: never invent inception at t=0
    for disturbance in trace.summary.get("disturbances", []):
        start, end = disturbance["start_ms"], disturbance.get("clearing_ms")
        last_end = (result.fault_episodes[-1].get("clearing_time_ms") or result.inception_time_ms) if result.fault_episodes else result.record_start_ms + 2 * trace.cycle_ms
        if disturbance["kind"] != "fault" or end is None or start <= last_end:
            continue
        after_close = any(close - 2 * trace.cycle_ms <= start <= close + 1000 for close in closes)
        trip_correlated = any(start - trace.cycle_ms <= at <= end + trace.cycle_ms for at in trip_times)
        if not trip_correlated and not after_close:
            continue
        if partial_start and not trip_correlated:
            continue  # a partial-dead-time record can also contain normal energization
        result.fault_episodes.append({"episode_index": len(result.fault_episodes), "inception_time_ms": start,
            "clearing_time_ms": end, "fault_duration_ms": end - start,
            "faulted_phases": disturbance.get("sagged_phases") or disturbance.get("high_current_phases") or [],
            "detection_method": "waveform_after_reclose" if after_close else "waveform_recurrent_fault",
            "confidence": .8, "trip_correlated": trip_correlated,
            "before_reclose": bool(closes and start < min(closes) - 2 * trace.cycle_ms),
            "reclose_events": [], "after_reclose": after_close,
            "partial_dead_time_capture": partial_start})
