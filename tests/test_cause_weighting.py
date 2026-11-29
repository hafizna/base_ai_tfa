"""Incident-level cause weighting across per-record readings.

The cases mirror real UIT JBT incidents: one fault recorded at both line
ends, one end by a relay that operated and the other by an external DFR
that saw the waveform alone.
"""

from webapp.api.incidents.cause_weighting import (
    STATUS_CONSISTENT,
    STATUS_INSUFFICIENT,
    STATUS_NEEDS_CONFIRMATION,
    STATUS_WAVEFORM_ONLY,
    assess_incident_cause,
)


def entry(record_id, cause, confidence, operated, role="inception"):
    return {"incident_record_id": record_id, "top_hypothesis": cause, "confidence": confidence,
            "protection_operated": operated, "evidence_role": role}


def test_the_relay_record_leads_over_an_external_dfr_that_disagrees():
    result = assess_incident_cause([
        entry("dfr", "PETIR", 0.92, operated=False),
        entry("relay", "HEWAN", 0.92, operated=True),
    ])
    assert result["status"] == STATUS_NEEDS_CONFIRMATION
    assert result["leading_hypothesis"] == "HEWAN"
    assert result["basis"] == "relay_record"
    assert result["basis_record_ids"] == ["relay"]
    assert result["disagreeing_record_ids"] == ["dfr"]
    assert result["confidence"] == 0.6
    assert result["incident_root_cause"] == "UNCONFIRMED"


def test_one_relay_record_alone_keeps_its_confidence():
    result = assess_incident_cause([entry("relay", "PETIR", 0.92, operated=True)])
    assert result["status"] == STATUS_CONSISTENT
    assert result["confidence"] == 0.92
    assert result["confidence_ceiling"] is None


def test_agreeing_waveform_only_records_are_capped():
    result = assess_incident_cause([
        entry("a", "PETIR", 0.9, operated=False),
        entry("b", "PETIR", 0.8, operated=False),
    ])
    assert result["status"] == STATUS_WAVEFORM_ONLY
    assert result["basis"] == "waveform_only"
    assert result["confidence"] == 0.75
    assert set(result["basis_record_ids"]) == {"a", "b"}


def test_disagreeing_waveform_only_records_need_confirmation():
    result = assess_incident_cause([
        entry("a", "PETIR", 0.92, operated=False),
        entry("b", "BENDA_ASING", 0.7, operated=False),
    ])
    assert result["status"] == STATUS_NEEDS_CONFIRMATION
    assert result["leading_hypothesis"] == "PETIR"
    assert result["confidence"] == 0.6


def test_an_aftermath_record_does_not_count_as_a_disagreement():
    result = assess_incident_cause([
        entry("trip", "LAYANG", 0.89, operated=True),
        entry("reclose", "PETIR", 0.79, operated=True, role="aftermath"),
    ])
    assert result["status"] == STATUS_CONSISTENT
    assert result["disagreeing_record_ids"] == []


def test_entries_without_the_relay_flag_count_as_waveform_only():
    result = assess_incident_cause([{"incident_record_id": "old", "top_hypothesis": "POHON", "confidence": 0.85}])
    assert result["status"] == STATUS_WAVEFORM_ONLY
    assert result["confidence"] == 0.75


def test_no_reading_is_insufficient():
    result = assess_incident_cause([entry("x", None, None, operated=True)])
    assert result["status"] == STATUS_INSUFFICIENT
    assert result["leading_hypothesis"] is None
