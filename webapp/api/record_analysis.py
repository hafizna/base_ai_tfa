"""Canonical single-record analysis result — Stage 0.

Builds one :class:`RecordAnalysis` per COMTRADE payload, combining:
  - the canonical :class:`~core.event_analysis.EventWindow` (timing),
  - the shared no-fault gate (:mod:`webapp.api.fault_detection`),
  - fault classification facts (phases/type/zone/trip/reclose), reusing the
    same feature extraction already used by ``relay_21``,
  - AI cause hypotheses (LightGBM via :mod:`webapp.api.ml_predict`),
  - data-quality / missing-evidence flags,
  - provenance (timing source + confidence, parser warnings, model version).

This module is the single place that assembles "the story" of one record.
Individual endpoints (SOE, locus events, electrical params, feature
extraction, report) should read timing from ``RecordAnalysis.event_window``
rather than recomputing it — see ``webapp/api/routers/relay_21.py``.

Explicitly NOT in scope here (Stage 1-2): multi-COMTRADE stitching, incident
grouping, correlation across bays/relays.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

from core.analog_trace import trace_payload
from core.cause_context import recorded_context, episode_signatures
from core.event_analysis import EventWindow, build_event_window
from core.line_selection import scope_payload_with_selection
from .fault_detection import detect_fault_presence
from .fault_reasoning import build_reasoning
from .record_facts import electrical_measurements, protection_operations


@dataclass
class RecordAnalysis:
    """Canonical single-COMTRADE analysis result."""

    record_id: str
    source_metadata: dict[str, Any]
    data_quality: dict[str, Any]
    event_window: Optional[EventWindow]
    fault_episodes: list[dict[str, Any]] = field(default_factory=list)
    protection_operations: list[dict[str, Any]] = field(default_factory=list)
    electrical_measurements: dict[str, Any] = field(default_factory=dict)
    analog_trace: dict[str, Any] = field(default_factory=dict)
    reasoning: dict[str, Any] = field(default_factory=dict)
    cause_hypotheses: list[dict[str, Any]] = field(default_factory=list)
    missing_evidence: list[dict[str, Any]] = field(default_factory=list)
    provenance: dict[str, Any] = field(default_factory=dict)

    # Convenience view split per the Stage 0 spec: observed facts vs.
    # interpretation vs. hypothesis vs. missing evidence must never be mixed.
    observed_facts: dict[str, Any] = field(default_factory=dict)
    protection_interpretation: dict[str, Any] = field(default_factory=dict)
    event_context: dict[str, Any] = field(default_factory=dict)
    episode_signatures: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "record_id": self.record_id,
            "source_metadata": self.source_metadata,
            "data_quality": self.data_quality,
            "event_window": self.event_window.to_dict() if self.event_window else None,
            "fault_episodes": self.fault_episodes,
            "protection_operations": self.protection_operations,
            "electrical_measurements": self.electrical_measurements,
            "analog_trace": self.analog_trace,
            "reasoning": self.reasoning,
            "observed_facts": self.observed_facts,
            "protection_interpretation": self.protection_interpretation,
            "event_context": self.event_context,
            "episode_signatures": self.episode_signatures,
            "cause_hypotheses": self.cause_hypotheses,
            "missing_evidence": self.missing_evidence,
            "provenance": self.provenance,
        }


def _source_metadata(payload: dict) -> dict[str, Any]:
    time = payload.get("time") or []
    return {
        "duration_s": round(float(time[-1]) - float(time[0]), 6) if len(time) >= 2 else None,
        "station_name": payload.get("station_name", ""),
        "rec_dev_id": payload.get("rec_dev_id", ""),
        "rev_year": payload.get("rev_year", ""),
        "frequency": payload.get("frequency"),
        "total_samples": payload.get("total_samples"),
        "trigger_time_s": payload.get("trigger_time"),
        "start_time_iso": payload.get("start_time_iso"),
        "trigger_time_iso": payload.get("trigger_time_iso"),
        "trigger_offset_s": payload.get("trigger_offset_s", payload.get("trigger_time")),
        "time_code": payload.get("time_code"),
        "local_code": payload.get("local_code"),
        "clock_quality": payload.get("clock_quality"),
    }


def _data_quality(payload: dict, event_window: Optional[EventWindow]) -> dict[str, Any]:
    channels = payload.get("analog_channels", [])
    has_voltage = any(c.get("measurement") == "voltage" for c in channels)
    has_current = any(c.get("measurement") == "current" for c in channels)
    status_channels = payload.get("status_channels", [])
    has_digital = len(status_channels) > 0
    # Distinct from has_digital_channels: this record MAY have digital
    # channels defined in the CFG but none of them ever asserted during the
    # capture window (e.g. a distance/OCR/GFR/CB-trip element never
    # picked up). A fault can still be visible on the analog waveform alone
    # (e.g. through-fault current, or the operating element/CB is on a
    # different device not wired into this CFG) - this flag exists so that
    # case is distinguishable from "protection operated" instead of being
    # silently read as equivalent.
    protection_operated = has_digital and any(any(ch.get("samples") or []) for ch in status_channels)
    return {
        "has_voltage_channels": has_voltage,
        "has_current_channels": has_current,
        "has_digital_channels": has_digital,
        "protection_operated": protection_operated,
        "current_only": has_current and not has_voltage,
        "analog_channel_count": len(channels),
        "status_channel_count": len(status_channels),
        "parser_warnings": list(payload.get("warnings") or []),
        "timing_warnings": list(event_window.warnings) if event_window else [],
    }


def _missing_evidence(payload: dict, data_quality: dict, event_window: Optional[EventWindow]) -> list[dict[str, Any]]:
    missing: list[dict[str, Any]] = []
    if not data_quality["has_voltage_channels"]:
        missing.append({
            "type": "VOLTAGE_CHANNELS",
            "description": "No voltage channels present - impedance/locus and voltage-sag evidence unavailable.",
        })
    if not data_quality["has_digital_channels"]:
        missing.append({
            "type": "DIGITAL_CHANNELS",
            "description": "No digital/status channels present - protection interpretation relies on waveform evidence only.",
        })
    if event_window is not None and event_window.method in ("no_fault_evidence", "insufficient_data"):
        missing.append({
            "type": "FAULT_EVIDENCE",
            "description": "No usable fault evidence found in this recording.",
        })
    if event_window is not None and event_window.method == "trigger_fallback":
        missing.append({
            "type": "DETECTED_INCEPTION",
            "description": "Canonical inception could not be detected; only the CFG trigger time is available.",
        })
    if event_window is not None and event_window.method == "dead_time_recording":
        # A reclose capture has no fault in it: fault clearing and the
        # protection operation that tripped the line belong to the earlier
        # record, so the fault-record checks below don't apply.
        missing.append({
            "type": "PRECEDING_FAULT_RECORD",
            "description": (
                "This recording starts during breaker dead time — attach the record of the fault that "
                "tripped the line to the same incident so the trip, dead time and reclose are read as one sequence."
            ),
        })
    elif event_window is not None and event_window.clearing_time_ms is None and event_window.inception_time_ms is not None:
        missing.append({
            "type": "CLEARING_EVIDENCE",
            "description": "Fault clearing time could not be determined from available evidence.",
        })
    if (
        data_quality["has_digital_channels"]
        and not data_quality["protection_operated"]
        and event_window is not None
        and event_window.inception_time_ms is not None
        and event_window.method != "dead_time_recording"
    ):
        missing.append({
            "type": "NO_PROTECTION_OPERATION",
            "description": (
                "A fault was detected from the analog waveform, but no digital/status channel in this "
                "recording (distance/OCR/GFR trip, CB trip, auto-reclose, etc.) ever asserted during the "
                "capture window. This may mean the capture window was too short to reach a trip decision, "
                "the operating protection element is on a different device not wired into this CFG, or the "
                "fault self-cleared before any element picked up - not that no fault occurred."
            ),
            "requires_review": True,
        })
    missing.append({
        "type": "REMOTE_END_RECORD",
        "description": "Remote-end COMTRADE has not been provided (single-record analysis only).",
    })
    return missing


def _analog_trace(line_payload: dict) -> dict[str, Any]:
    trace = trace_payload(line_payload)
    return trace.to_dict() if trace is not None else {}


def build_record_analysis(analysis_id: str, payload: dict) -> RecordAnalysis:
    """Build the canonical :class:`RecordAnalysis` for a stored COMTRADE payload.

    Includes every detected episode within this record, without cross-record
    correlation. ``fault_episodes`` schema is a list so incident analysis can extend
    it to multiple episodes without a breaking change here.
    """
    event_window = build_event_window(payload)
    source_metadata = _source_metadata(payload)
    # Which line this record is analysed on when one DFR file carries several
    # lines; the timing/gate/AI below all run on that line only.
    line_payload, line_selection = scope_payload_with_selection(payload)
    data_quality = _data_quality(line_payload, event_window)
    data_quality["multi_line_record"] = line_selection is not None

    det = detect_fault_presence(payload)
    no_fault = det.no_fault

    provenance = {
        "timing_source": event_window.method if event_window else "insufficient_data",
        "timing_confidence": round(event_window.confidence, 3) if event_window else 0.0,
        "no_fault_gate_reasons": det.reasons,
        "line_selection": line_selection.to_dict() if line_selection else None,
        "schema_version": "stage0",
    }

    observed_facts: dict[str, Any] = {
        "faulted_phases": event_window.faulted_phases if event_window else [],
        "reclose_attempted": bool(event_window and (
            event_window.reclose_events or (event_window.sequence or {}).get("reclose_attempts")
        )),
        "reclose_events": event_window.reclose_events if event_window else [],
        # The record ended with these phases still open (dead time running):
        # it cannot show the reclose, which is not the same as a lockout.
        "open_at_end_phases": event_window.open_at_end_phases if event_window else [],
        "sequence": event_window.sequence if event_window else {},
    }

    protection_interpretation: dict[str, Any] = {}
    fault_episodes: list[dict[str, Any]] = []

    if event_window and event_window.method == "dead_time_recording":
        # Checked before the no-fault gate: a line re-energized from the far
        # end with this breaker still open carries no current step, yet it is
        # part of a protection sequence, not a spurious trigger.
        last_reclose = (event_window.reclose_events or [{}])[-1]
        outcome = {True: "successful", False: "failed"}.get(last_reclose.get("success"), "outcome not determinable")
        protection_interpretation = {
            "event_class": "RECLOSE_CAPTURE",
            "summary": (
                f"Recording starts during breaker dead time and captures the reclose ({outcome}); "
                "the fault itself was recorded before this file."
            ),
        }
    elif no_fault:
        protection_interpretation = {
            "event_class": "NO_FAULT_TRIGGER",
            "summary": "Recording triggered without protection operating and without a fault signature.",
        }
    elif event_window and event_window.inception_time_ms is not None:
        episode = {
            "episode_index": 0,
            "inception_time_ms": event_window.inception_time_ms,
            "clearing_time_ms": event_window.clearing_time_ms,
            "fault_duration_ms": event_window.fault_duration_ms,
            "faulted_phases": event_window.faulted_phases,
            "detection_method": event_window.method,
            "confidence": event_window.confidence,
            "reclose_events": event_window.reclose_events,
        }
        fault_episodes = event_window.fault_episodes or [episode]
        protection_interpretation = {
            "event_class": "RECLOSE_REFAULT_SOTF" if event_window.sequence.get("sotf_after_reclose")
                else "RECLOSE_FAILED" if event_window.sequence.get("restoration_outcome") == "failed"
                else "RECLOSE_SUCCESSFUL" if event_window.sequence.get("restoration_outcome") == "successful" else "FAULT_EVENT",
            "summary": "Fault detected from available waveform/status evidence.",
        }
    else:
        protection_interpretation = {
            "event_class": "UNDETERMINED",
            "summary": "Fault presence could not be confirmed or denied from available evidence.",
        }

    missing_evidence = _missing_evidence(payload, data_quality, event_window)
    if line_selection is not None and line_selection.requires_review:
        missing_evidence.append({
            "type": "MULTI_LINE_DISTURBANCE",
            "description": line_selection.summary,
            "requires_review": True,
        })

    # Measured facts on the analysed line, for the incident story, and the
    # reasoning chain drawn from them (one place for every per-fault conclusion).
    measurements = electrical_measurements(line_payload, event_window)
    analog_trace = event_window._analog_trace.to_dict() if event_window._analog_trace else _analog_trace(line_payload)
    reasoning = build_reasoning(
        line_payload, event_window, analog_trace, measurements,
        event_class=protection_interpretation.get("event_class"),
        gate_reasons=det.reasons,
    )

    return RecordAnalysis(
        record_id=analysis_id,
        source_metadata=source_metadata,
        data_quality=data_quality,
        event_window=event_window,
        fault_episodes=fault_episodes,
        protection_operations=protection_operations(line_payload, event_window),
        electrical_measurements=measurements,
        analog_trace=analog_trace,
        reasoning=reasoning,
        cause_hypotheses=[],
        missing_evidence=missing_evidence,
        provenance=provenance,
        observed_facts=observed_facts,
        protection_interpretation=protection_interpretation,
        event_context=recorded_context(event_window),
        episode_signatures=episode_signatures(line_payload, event_window),
    )
