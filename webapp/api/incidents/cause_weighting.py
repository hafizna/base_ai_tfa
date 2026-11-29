"""Which per-record cause reading an incident leans on, and how far.

Reconstruction keeps one cause reading per record and never averages them
(``reconstruction._physical_cause_evidence``). This module adds the step an
engineer takes when the readings are laid side by side: a relay record that
shows the protection operating outweighs a recorder that saw the waveform
alone, and readings that disagree are a question for the unit, not a
confident answer.

It never confirms a root cause. ``incident_root_cause`` stays
``"UNCONFIRMED"``; the assessment names a leading hypothesis, the records it
rests on, and the highest confidence the incident may show.
"""

from __future__ import annotations

from typing import Any, Optional

# Readings agree and at least one comes from a relay that operated.
STATUS_CONSISTENT = "CONSISTENT"
# Readings agree but none comes from a relay that operated.
STATUS_WAVEFORM_ONLY = "WAVEFORM_ONLY"
# Readings disagree: the unit confirms the cause.
STATUS_NEEDS_CONFIRMATION = "NEEDS_CONFIRMATION"
# No inception record carries a cause reading.
STATUS_INSUFFICIENT = "INSUFFICIENT"

# Highest confidence the incident may show for each status. None leaves the
# record's own (already capped) confidence as it is.
CONFIDENCE_CEILING = {
    STATUS_CONSISTENT: None,
    STATUS_WAVEFORM_ONLY: 0.75,
    STATUS_NEEDS_CONFIRMATION: 0.6,
    STATUS_INSUFFICIENT: None,
}

_SUMMARY = {
    STATUS_CONSISTENT: "Rekaman sepakat dan didukung rekaman rele yang bekerja.",
    STATUS_WAVEFORM_ONLY: "Rekaman sepakat, tetapi tidak ada rekaman rele yang bekerja. Sebab hanya dari bentuk gelombang.",
    STATUS_NEEDS_CONFIRMATION: "Rekaman tidak sepakat. Sebab perlu dikonfirmasi unit.",
    STATUS_INSUFFICIENT: "Tidak ada rekaman gangguan dengan pembacaan sebab.",
}


def _weight(entry: dict[str, Any]) -> str:
    """"relay" for a record whose protection operated, else "waveform"."""
    return "relay" if entry.get("protection_operated") is True else "waveform"


def _confidence(entry: dict[str, Any]) -> float:
    value = entry.get("confidence")
    return float(value) if isinstance(value, (int, float)) else 0.0


def assess_incident_cause(record_entries: list[dict[str, Any]]) -> dict[str, Any]:
    """The incident's leading cause hypothesis from its per-record entries.

    Only "inception" records count, as in the consistency label: a record
    that captured the aftermath of another record's fault is not evidence
    about its cause.
    """
    readings = [
        e for e in record_entries
        if e.get("evidence_role", "inception") == "inception" and e.get("top_hypothesis")
    ]
    if not readings:
        return {
            "status": STATUS_INSUFFICIENT,
            "leading_hypothesis": None,
            "basis_record_ids": [],
            "disagreeing_record_ids": [],
            "confidence": None,
            "confidence_ceiling": None,
            "summary": _SUMMARY[STATUS_INSUFFICIENT],
            "incident_root_cause": "UNCONFIRMED",
        }

    relay = [e for e in readings if _weight(e) == "relay"]
    pool = relay or readings
    lead = max(pool, key=_confidence)
    hypothesis = lead["top_hypothesis"]
    disagreeing = [e for e in readings if e["top_hypothesis"] != hypothesis]

    if disagreeing:
        status = STATUS_NEEDS_CONFIRMATION
    elif relay:
        status = STATUS_CONSISTENT
    else:
        status = STATUS_WAVEFORM_ONLY

    ceiling = CONFIDENCE_CEILING[status]
    confidence: Optional[float] = _confidence(lead)
    if ceiling is not None and confidence > ceiling:
        confidence = ceiling

    return {
        "status": status,
        "leading_hypothesis": hypothesis,
        "basis": "relay_record" if relay else "waveform_only",
        "basis_record_ids": [e.get("incident_record_id") for e in pool if e["top_hypothesis"] == hypothesis],
        "disagreeing_record_ids": [e.get("incident_record_id") for e in disagreeing],
        "readings": [
            {
                "incident_record_id": e.get("incident_record_id"),
                "hypothesis": e["top_hypothesis"],
                "confidence": e.get("confidence"),
                "weight": _weight(e),
            }
            for e in readings
        ],
        "confidence": round(confidence, 3) if confidence is not None else None,
        "confidence_ceiling": ceiling,
        "summary": _SUMMARY[status],
        "incident_root_cause": "UNCONFIRMED",
    }
