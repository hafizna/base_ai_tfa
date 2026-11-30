import pytest

from webapp.api.incidents.external_evidence import (
    ClaimError, ManualImportAdapter, RifleApiAdapter, assess_external, validate_claim,
)


def cause(value, source="SMDE_RIFLE", status="REPORTED", ref="x"):
    return {"kind": "CAUSE", "source_system": source, "value": value, "status": status, "source_ref": ref}


def test_validate_rejects_unknown_kind_and_bad_location():
    with pytest.raises(ClaimError):
        validate_claim({"kind": "WEATHER", "source_system": "PATROL"})
    with pytest.raises(ClaimError):
        validate_claim({"kind": "LOCATION", "source_system": "PATROL", "value": {}})


def test_only_confirmed_field_cause_confirms_root_cause():
    out = assess_external([cause("PETIR", status="CONFIRMED")], {"leading_hypothesis": "PETIR"})
    assert out["incident_root_cause"] == "UNCONFIRMED"           # SMDE is not the field
    out = assess_external([cause("LAYANG", source="PATROL", status="CONFIRMED", ref="P-1")],
                          {"leading_hypothesis": "PETIR"})
    assert out["incident_root_cause"] == "LAYANG"
    assert out["root_cause_basis"] == ["P-1"]
    assert {"type": "RECORDS_DISAGREE_WITH_EXTERNAL", "records": "PETIR", "external": ["LAYANG"]} in out["conflicts"]


def test_disagreeing_field_reports_stay_unconfirmed():
    out = assess_external([
        cause("PETIR", source="PATROL", status="CONFIRMED"),
        cause("POHON", source="FIELD_INSPECTION", status="CONFIRMED"),
    ])
    assert out["incident_root_cause"] == "UNCONFIRMED"
    assert out["conflicts"][0]["type"] == "FIELD_SOURCES_DISAGREE"


def test_location_spread_between_sources():
    out = assess_external([
        {"kind": "LOCATION", "source_system": "LOCAL_DE_FL", "value": {"distance_km": 16.3}, "uncertainty": 0.5},
        {"kind": "LOCATION", "source_system": "SMDE_RIFLE", "value": {"distance_km": 17.1}},
    ])
    assert out["location_spread_km"] == pytest.approx(0.8)


def test_manual_import_reads_rows_and_reports_errors():
    text = (
        "kind,source_system,source_ref,value,distance_km,tower,status\n"
        "CAUSE,PATROL,P-7,petir,,,CONFIRMED\n"
        "LOCATION,SMDE_RIFLE,R-3,,16.4,,REPORTED\n"
        "LOCATION,SMDE_RIFLE,R-4,,,,REPORTED\n"
    )
    adapter = ManualImportAdapter(text)
    claims = adapter.fetch()
    assert [c["kind"] for c in claims] == ["CAUSE", "LOCATION"]
    assert claims[0]["value"] == "PETIR"
    assert adapter.errors[0]["line"] == 4


def test_rifle_adapter_says_not_integrated():
    adapter = RifleApiAdapter()
    assert adapter.fetch() == [] and adapter.status == "NOT_INTEGRATED"
