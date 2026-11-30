"""Stage 1 incident API (FastAPI router) tests.

Exercises the HTTP layer end-to-end via TestClient, using the real app so
that wiring in webapp/api/main.py (router registration) is also verified.
Also checks that adding the incidents router did not disturb existing
Stage 0 endpoints (upload/canonical).
"""

from __future__ import annotations

import importlib

import pytest
from fastapi.testclient import TestClient

from tests.fixtures import synthetic_records as sr


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("INCIDENTS_DATA_DIR", str(tmp_path / "incidents_api"))
    monkeypatch.delenv("DATABASE_URL", raising=False)

    from webapp.api.incidents import storage as incident_storage_module
    importlib.reload(incident_storage_module)
    from webapp.api.incidents import service as incident_service_module
    importlib.reload(incident_service_module)
    from webapp.api.routers import incidents as incidents_router_module
    importlib.reload(incidents_router_module)

    from webapp.api import main as main_module
    importlib.reload(main_module)

    with TestClient(main_module.app) as test_client:
        yield test_client


def _upload_payload(test_client: TestClient, payload: dict) -> str:
    from webapp.api.storage import save_analysis
    return save_analysis(payload)


def test_health_endpoint_unaffected(client):
    resp = client.get("/api/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


def test_create_list_get_incident(client):
    resp = client.post("/api/incidents", json={"title": "API incident"})
    assert resp.status_code == 200
    incident_id = resp.json()["incident_id"]

    resp = client.get("/api/incidents")
    assert resp.status_code == 200
    assert any(i["incident_id"] == incident_id for i in resp.json())

    resp = client.get(f"/api/incidents/{incident_id}")
    assert resp.status_code == 200
    assert resp.json()["title"] == "API incident"
    assert resp.json()["records"] == []


def test_get_missing_incident_404(client):
    resp = client.get("/api/incidents/does-not-exist")
    assert resp.status_code == 404


def test_patch_incident(client):
    incident_id = client.post("/api/incidents", json={"title": "Patch me"}).json()["incident_id"]
    resp = client.patch(f"/api/incidents/{incident_id}", json={"status": "OPEN", "bay_name": "Bay 1"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "OPEN"
    assert body["bay_name"] == "Bay 1"


def test_patch_invalid_status_422_or_400(client):
    incident_id = client.post("/api/incidents", json={"title": "Bad status"}).json()["incident_id"]
    resp = client.patch(f"/api/incidents/{incident_id}", json={"status": "NOT_A_STATUS"})
    assert resp.status_code == 400


def test_attach_and_list_records(client):
    incident_id = client.post("/api/incidents", json={"title": "Attach test"}).json()["incident_id"]
    analysis_id = _upload_payload(client, sr.transient_slg_successful_reclose())

    resp = client.post(f"/api/incidents/{incident_id}/records", json={"analysis_id": analysis_id, "attachment_role": "PRIMARY"})
    assert resp.status_code == 200
    assert resp.json()["analysis_id"] == analysis_id

    resp = client.get(f"/api/incidents/{incident_id}/records")
    assert resp.status_code == 200
    assert len(resp.json()) == 1


def test_attach_duplicate_returns_409(client):
    incident_id = client.post("/api/incidents", json={"title": "Dup API test"}).json()["incident_id"]
    analysis_id = _upload_payload(client, sr.transient_slg_successful_reclose())
    client.post(f"/api/incidents/{incident_id}/records", json={"analysis_id": analysis_id})

    resp = client.post(f"/api/incidents/{incident_id}/records", json={"analysis_id": analysis_id})
    assert resp.status_code == 409


def test_detach_record(client):
    incident_id = client.post("/api/incidents", json={"title": "Detach API test"}).json()["incident_id"]
    analysis_id = _upload_payload(client, sr.transient_slg_successful_reclose())
    incident_record_id = client.post(
        f"/api/incidents/{incident_id}/records", json={"analysis_id": analysis_id}
    ).json()["incident_record_id"]

    resp = client.delete(f"/api/incidents/{incident_id}/records/{incident_record_id}")
    assert resp.status_code == 200

    resp = client.get(f"/api/incidents/{incident_id}/records")
    assert resp.json() == []


def test_reorder_records_endpoint(client):
    incident_id = client.post("/api/incidents", json={"title": "Reorder API test"}).json()["incident_id"]
    a1 = _upload_payload(client, sr.transient_slg_successful_reclose())
    a2 = _upload_payload(client, sr.permanent_fault_failed_reclose())
    r1 = client.post(f"/api/incidents/{incident_id}/records", json={"analysis_id": a1}).json()["incident_record_id"]
    r2 = client.post(f"/api/incidents/{incident_id}/records", json={"analysis_id": a2}).json()["incident_record_id"]

    resp = client.patch(f"/api/incidents/{incident_id}/records/order", json={"incident_record_ids": [r2, r1]})
    assert resp.status_code == 200
    ordered = resp.json()
    assert ordered[0]["incident_record_id"] == r2


def test_evidence_endpoints(client):
    incident_id = client.post("/api/incidents", json={"title": "Evidence API test"}).json()["incident_id"]
    resp = client.post(
        f"/api/incidents/{incident_id}/evidence",
        json={"evidence_type": "FIELD_INSPECTION", "description": "Broken insulator found", "confidence": "CONFIRMED"},
    )
    assert resp.status_code == 200
    evidence_id = resp.json()["evidence_id"]

    resp = client.get(f"/api/incidents/{incident_id}/evidence")
    assert len(resp.json()) == 1

    resp = client.delete(f"/api/incidents/{incident_id}/evidence/{evidence_id}")
    assert resp.status_code == 200
    assert client.get(f"/api/incidents/{incident_id}/evidence").json() == []


def test_feedback_endpoints(client):
    incident_id = client.post("/api/incidents", json={"title": "Feedback API test"}).json()["incident_id"]
    resp = client.post(f"/api/incidents/{incident_id}/feedback", json={"operator": "op1", "notes": "ok"})
    assert resp.status_code == 200

    resp = client.get(f"/api/incidents/{incident_id}/feedback")
    assert len(resp.json()) == 1
    assert resp.json()[0]["operator"] == "op1"


def test_refresh_snapshots_endpoint(client):
    incident_id = client.post("/api/incidents", json={"title": "Refresh test"}).json()["incident_id"]
    analysis_id = _upload_payload(client, sr.transient_slg_successful_reclose())
    client.post(f"/api/incidents/{incident_id}/records", json={"analysis_id": analysis_id})

    resp = client.post(f"/api/incidents/{incident_id}/refresh-snapshots")
    assert resp.status_code == 200
    assert len(resp.json()) == 1


def test_delete_incident_archives(client):
    incident_id = client.post("/api/incidents", json={"title": "Archive test"}).json()["incident_id"]
    resp = client.delete(f"/api/incidents/{incident_id}")
    assert resp.status_code == 200

    resp = client.get("/api/incidents")
    assert not any(i["incident_id"] == incident_id for i in resp.json())


def test_existing_upload_and_canonical_endpoints_still_work(client):
    """Backward compatibility: Stage 0 upload/canonical flow works unchanged
    with the incidents router mounted."""
    payload = sr.transient_slg_successful_reclose()
    analysis_id = _upload_payload(client, payload)

    resp = client.get(f"/api/analysis/{analysis_id}/canonical")
    assert resp.status_code == 200
    body = resp.json()
    assert body["record_id"] == analysis_id
    assert body["event_window"]["inception_time_ms"] is not None


def test_propose_groups_endpoint(client):
    a1 = _upload_payload(client, sr.transient_slg_successful_reclose())
    a2 = _upload_payload(client, sr.permanent_fault_failed_reclose())
    resp = client.post("/api/incidents/propose-groups", json={"analysis_ids": [a1, a2]})
    assert resp.status_code == 200
    body = resp.json()
    ids = sorted(i for g in body["groups"] for i in g["analysis_ids"])
    assert ids == sorted([a1, a2])
    assert all("group_key" in g and g["status"] in {"PROPOSED", "NEEDS_REVIEW", "SINGLE_RECORD"} for g in body["groups"])
    assert client.get("/api/incidents").json() == []   # proposing creates nothing


def test_propose_groups_unknown_analysis_404(client):
    resp = client.post("/api/incidents/propose-groups", json={"analysis_ids": ["missing"]})
    assert resp.status_code == 404


def test_evidence_claim_and_csv_import(client):
    incident_id = client.post("/api/incidents", json={"title": "Claims"}).json()["incident_id"]
    resp = client.post(f"/api/incidents/{incident_id}/evidence", json={
        "evidence_type": "PATROL_REPORT",
        "claim": {"kind": "CAUSE", "source_system": "PATROL", "value": "layang", "status": "CONFIRMED"},
    })
    assert resp.status_code == 200 and resp.json()["claim"]["value"] == "LAYANG"
    bad = client.post(f"/api/incidents/{incident_id}/evidence", json={
        "evidence_type": "PATROL_REPORT", "claim": {"kind": "NOPE", "source_system": "PATROL"},
    })
    assert bad.status_code == 422
    csv_text = "kind,source_system,value,distance_km,status\nLOCATION,SMDE_RIFLE,,12.5,REPORTED\nCAUSE,BOGUS,petir,,REPORTED\n"
    resp = client.post(f"/api/incidents/{incident_id}/evidence/import",
                       files={"file": ("rifle.csv", csv_text.encode(), "text/csv")})
    assert resp.status_code == 200
    body = resp.json()
    assert len(body["created_evidence_ids"]) == 1 and body["errors"][0]["line"] == 3


def test_reconstruction_carries_external_evidence(client):
    incident_id = client.post("/api/incidents", json={"title": "With claims"}).json()["incident_id"]
    analysis_id = _upload_payload(client, sr.transient_slg_successful_reclose())
    assert client.post(f"/api/incidents/{incident_id}/records", json={"analysis_id": analysis_id}).status_code == 200
    client.post(f"/api/incidents/{incident_id}/evidence", json={
        "evidence_type": "PATROL_REPORT",
        "claim": {"kind": "CAUSE", "source_system": "PATROL", "value": "PETIR", "status": "CONFIRMED", "source_ref": "P-9"},
    })
    resp = client.post(f"/api/incidents/{incident_id}/reconstruct", json={})
    assert resp.status_code == 200
    ext = resp.json()["physical_cause_evidence"]["external_evidence"]
    assert ext["incident_root_cause"] == "PETIR" and ext["root_cause_basis"] == ["P-9"]


def _cfg_dat(station: str, dev: str, start: str, n: int = 400):
    import numpy as np
    cfg = "\n".join([
        f"{station},{dev},1999", "4,4A,0D",
        "1,IA,A,,A,1.0,0.0,0.0,-99999,99999,1,1,P",
        "2,IB,B,,A,1.0,0.0,0.0,-99999,99999,1,1,P",
        "3,IC,C,,A,1.0,0.0,0.0,-99999,99999,1,1,P",
        "4,VA,A,,kV,0.01,0.0,0.0,-99999,99999,1,1,P",
        "50", "1", f"1000,{n}", start, start, "ASCII", "1",
    ])
    rows = []
    for i in range(n):
        amp = 3000 if 100 <= i < 160 else 300
        w = 2 * np.pi * 50 * i / 1000
        rows.append(f"{i + 1},{i * 1000},{int(amp * np.sin(w))},{int(300 * np.sin(w - 2.09))},"
                    f"{int(300 * np.sin(w + 2.09))},{int((3000 if 100 <= i < 160 else 8000) * np.sin(w))}")
    return cfg.encode(), "\n".join(rows).encode()


def test_ingest_propose_and_create_from_group(client):
    files = []
    for name, (station, dev, start) in {
        "A/kudus": ("GI KUDUS", "JEKULO 1", "01/03/2026,14:20:00.000000"),
        "B/jekulo": ("GI JEKULO", "KUDUS 1", "01/03/2026,14:20:00.020000"),
        "C/other": ("GI UNGARAN", "PEDAN 2", "05/03/2026,09:00:00.000000"),
    }.items():
        cfg, dat = _cfg_dat(station, dev, start)
        files += [("files", (f"{name}.cfg", cfg, "text/plain")), ("files", (f"{name}.dat", dat, "text/plain"))]
    resp = client.post("/api/incidents/ingest-propose", files=files)
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert len(body["records"]) == 3 and body["errors"] == []
    multi = [g for g in body["groups"] if len(g["analysis_ids"]) == 2]
    assert len(multi) == 1
    assert client.get("/api/incidents").json() == []                    # nothing attached yet
    created = client.post("/api/incidents/from-group", json={"analysis_ids": multi[0]["analysis_ids"]})
    assert created.status_code == 200, created.text
    assert len(created.json()["record_ids"]) == 2
    assert "KUDUS" in created.json()["title"].upper()
