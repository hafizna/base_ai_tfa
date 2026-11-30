from datetime import datetime, timedelta, timezone

from webapp.api.incidents.grouping import propose_groups
from webapp.api.incidents.models import IncidentRecord

T0 = datetime(2026, 3, 1, 14, 20, 0, tzinfo=timezone(timedelta(hours=7)))


def rec(aid, station, device, start, fault_ms=100.0, phases=("A",), bay=None, no_fault=False):
    snapshot = {
        "source_metadata": {"station_name": station, "rec_dev_id": device},
        "analog_trace": {"summary": {} if no_fault else {"fault_start_ms": fault_ms, "high_current_phases": list(phases)}},
    }
    return IncidentRecord(
        incident_record_id=f"ir_{aid}", incident_id="", analysis_id=aid,
        bay_name=bay, record_start_iso=start.isoformat(), canonical_snapshot=snapshot,
    )


def groups_of(result):
    return sorted(tuple(g["analysis_ids"]) for g in result["groups"])


def test_same_recorder_trip_and_reclose_group():
    r = propose_groups([
        rec("a1", "GI KUDUS", "JEKULO 1", T0),
        rec("a2", "GI KUDUS", "JEKULO 1", T0 + timedelta(seconds=1.2), no_fault=True),
        rec("a3", "GI KUDUS", "JEKULO 1", T0 + timedelta(hours=3)),
    ])
    assert groups_of(r) == [("a1", "a2"), ("a3",)]


def test_far_end_line_match_with_time_zone_offset():
    r = propose_groups([
        rec("a1", "GI KUDUS", "JEKULO 1", T0),
        rec("b1", "GI JEKULO", "KUDUS 1", T0 - timedelta(hours=7) + timedelta(milliseconds=30)),
    ])
    assert groups_of(r) == [("a1", "b1")]
    link = r["groups"][0]["links"][0]
    assert link["reason"] == "far_end_line_match"
    assert abs(link["zone_offset_h"]) == 7


def test_drifted_far_end_needs_review_not_merged():
    r = propose_groups([
        rec("a1", "GI KUDUS", "JEKULO 1", T0),
        rec("b1", "GI JEKULO", "KUDUS 1", T0 + timedelta(minutes=19)),
    ])
    assert groups_of(r) == [("a1",), ("b1",)]
    assert r["review_links"][0]["reason"] == "far_end_clock_drift"
    assert all(g["status"] == "NEEDS_REVIEW" for g in r["groups"])


def test_unrelated_stations_coincident_only_flagged():
    r = propose_groups([
        rec("a1", "GI KUDUS", "JEKULO 1", T0),
        rec("c1", "GI UNGARAN", "PEDAN 2", T0 + timedelta(milliseconds=600)),
    ])
    assert groups_of(r) == [("a1",), ("c1",)]
    assert r["review_links"][0]["reason"] == "time_only_coincident"


def test_incompatible_phases_go_to_review():
    r = propose_groups([
        rec("a1", "GI KUDUS", "JEKULO 1", T0, phases=("A",)),
        rec("b1", "GI JEKULO", "KUDUS 1", T0, phases=("B",)),
    ])
    assert groups_of(r) == [("a1",), ("b1",)]
    link = r["review_links"][0]
    assert link["reason"] == "phase_mismatch" and link["matched_as"] == "far_end_line_match"


def test_pln_short_code_matches_far_end():
    r = propose_groups([
        rec("a1", "GI CIGERELENG", "1", T0, bay=None),
        rec("b1", "GI CIBEUREUM", "CGRLG 2", T0 + timedelta(milliseconds=20)),
    ])
    assert groups_of(r) == [("a1", "b1")]


def test_short_code_station_is_same_station():
    r = propose_groups([
        rec("a1", "GI BUMIAYU", "KALIBAKAL 1-2", T0),
        rec("b1", "GI BMAYU", "2", T0 + timedelta(milliseconds=300)),
    ])
    assert groups_of(r) == [("a1", "b1")]


def test_same_station_relay_and_dfr():
    r = propose_groups([
        rec("a1", "GI KUDUS", "P546 JEKULO", T0),
        rec("d1", "Kudus", "DFR BAY 3", T0 + timedelta(milliseconds=400)),
    ])
    assert groups_of(r) == [("a1", "d1")]


def test_group_key_is_order_independent():
    records = [
        rec("a1", "GI KUDUS", "JEKULO 1", T0),
        rec("b1", "GI JEKULO", "KUDUS 1", T0),
    ]
    k1 = propose_groups(records)["groups"][0]["group_key"]
    k2 = propose_groups(list(reversed(records)))["groups"][0]["group_key"]
    assert k1 == k2


def test_placeholder_header_is_not_a_recorder():
    r = propose_groups([
        rec("a1", "Station name", "Object name_0", T0),
        rec("a2", "Station name", "Object name_0", T0 + timedelta(seconds=5)),
    ])
    assert groups_of(r) == [("a1",), ("a2",)]


def test_voltage_prefix_does_not_split_station():
    r = propose_groups([
        rec("a1", "GI 150KV KEBUMEN", "GOMBONG 1", T0),
        rec("b1", "150kV GI Kebumen", "DFR", T0 + timedelta(milliseconds=200)),
    ])
    assert groups_of(r) == [("a1", "b1")]


from webapp.api.incidents.context_registry import ContextRegistry

CTX = ContextRegistry(
    names={"RWALO": "Rawalo", "PBLGA": "Purbalingga", "KLBKL": "Kalibakal", "UNGAR": "Ungaran"},
    relations=[("RWALO", "PBLGA", "150"), ("RWALO", "KLBKL", "150")],
    crosswalk={("NR", "LINE_DISTANCE_RELAY"): ("PBLGA", {"RWALO"})},
)


def test_crosswalk_resolves_placeholder_header():
    r = propose_groups([
        rec("a1", "GI RAWALO", "BAY 3", T0),
        rec("b1", "NR", "LINE_DISTANCE_RELAY", T0 + timedelta(milliseconds=20)),
    ], CTX)
    assert groups_of(r) == [("a1", "b1")]
    assert r["groups"][0]["gi_codes"] == ["PBLGA", "RWALO"]


def test_sld_relation_links_neighbours_on_agreeing_clocks_only():
    near = propose_groups([
        rec("a1", "GI RAWALO", "BAY 3", T0),
        rec("b1", "GI KALIBAKAL", "BAY 1", T0 + timedelta(milliseconds=30)),
    ], CTX)
    assert near["groups"][0]["links"][0]["reason"] == "far_end_sld_relation"
    far = propose_groups([
        rec("a1", "GI RAWALO", "BAY 3", T0),
        rec("b1", "GI KALIBAKAL", "BAY 1", T0 + timedelta(minutes=19)),
    ], CTX)
    assert groups_of(far) == [("a1",), ("b1",)]


def test_unrelated_gis_not_linked_by_registry():
    r = propose_groups([
        rec("a1", "GI PURBALINGGA", "BAY 3", T0),
        rec("b1", "GI UNGARAN", "BAY 1", T0 + timedelta(milliseconds=600)),
    ], CTX)
    assert groups_of(r) == [("a1",), ("b1",)]


def test_coded_same_site_with_drift_goes_to_review():
    ctx = ContextRegistry(names={"KSGHN": "Kesugihan", "KSGHN7": "GITET Kesugihan"}, relations=[])
    r = propose_groups([
        rec("a1", "GITET KESUGIHAN", "TASIK 1", T0),
        rec("b1", "GI KESUGIHAN", "GOMBONG 1", T0 + timedelta(minutes=19)),
    ], ctx)
    assert groups_of(r) == [("a1",), ("b1",)]
    assert r["review_links"][0]["reason"] == "same_station_clock_drift"


def test_clock_offset_learned_from_two_events():
    late = timedelta(minutes=19, seconds=3)
    t1 = T0 + timedelta(days=30)
    r = propose_groups([
        rec("a1", "GI KUDUS", "JEKULO 1", T0),
        rec("b1", "GI JEKULO", "KUDUS 1", T0 + late),
        rec("a2", "GI KUDUS", "JEKULO 1", t1),
        rec("b2", "GI JEKULO", "KUDUS 1", t1 + late + timedelta(milliseconds=400)),
    ])
    assert groups_of(r) == [("a1", "b1"), ("a2", "b2")]
    assert all(l["reason"] == "clock_corrected_match" for g in r["groups"] for l in g["links"])
    corr = r["clock_corrections"][0]
    assert corr["events"] == 2 and abs(abs(corr["offset_s"]) - 1143) < 1


def test_single_drift_event_is_not_learned():
    r = propose_groups([
        rec("a1", "GI KUDUS", "JEKULO 1", T0),
        rec("b1", "GI JEKULO", "KUDUS 1", T0 + timedelta(minutes=19)),
    ])
    assert r["clock_corrections"] == []
    assert groups_of(r) == [("a1",), ("b1",)]


def test_inconsistent_offsets_are_not_learned():
    t1 = T0 + timedelta(days=30)
    r = propose_groups([
        rec("a1", "GI KUDUS", "JEKULO 1", T0),
        rec("b1", "GI JEKULO", "KUDUS 1", T0 + timedelta(minutes=19)),
        rec("a2", "GI KUDUS", "JEKULO 1", t1),
        rec("b2", "GI JEKULO", "KUDUS 1", t1 + timedelta(minutes=7)),
    ])
    assert r["clock_corrections"] == []


def test_slow_drift_across_weeks_is_learned():
    t1 = T0 + timedelta(days=12)
    r = propose_groups([
        rec("a1", "GI KUDUS", "JEKULO 1", T0),
        rec("b1", "GI JEKULO", "KUDUS 1", T0 + timedelta(seconds=134.4)),
        rec("a2", "GI KUDUS", "JEKULO 1", t1),
        rec("b2", "GI JEKULO", "KUDUS 1", t1 + timedelta(seconds=138.7)),
    ])
    assert groups_of(r) == [("a1", "b1"), ("a2", "b2")]
    assert r["clock_corrections"][0]["drift_s_per_day"] is not None
