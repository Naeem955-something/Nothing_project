"""Comprehensive pytest suite verifying unit logic and FastAPI API endpoints."""

import os
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ["DB_PATH"] = str(Path(__file__).resolve().parent / "test_project1.db")

from app.config import CAP_OFFLINE, CAP_STALE  # noqa: E402
from app.db import db_session, fetch_dicts  # noqa: E402
from app.ingest import CitizenReportRow, resolve_report_location  # noqa: E402
from app.main import app  # noqa: E402


@pytest.fixture(scope="module")
def client():
    db_file = Path(os.environ["DB_PATH"])
    if db_file.exists():
        db_file.unlink()
    with TestClient(app) as c:
        yield c
    if db_file.exists():
        db_file.unlink()


def test_health_and_metrics(client):
    r = client.get("/health")
    assert r.status_code == 200
    h = r.json()
    assert h["database"]["connected"] is True
    assert h["database"]["dmas"] == 8
    assert h["ingest"]["rejected_rows"] >= 6

    m = client.get("/metrics")
    assert m.status_code == 200
    assert m.json()["rejected_ingest_count"] >= 6


def test_invalid_ingest_rejection_via_api(client):
    payload = {
        "source_type": "metrics",
        "source_name": "pytest_bad_batch",
        "rows": [
            {"dma_id": "DMA-XXX-999", "ts": "2025-12-02T00:00:00Z", "metered_consumption_kl": "100", "night_flow_kl_h": "10", "inflow_kl": "110", "data_quality_flags": "ok"},
            {"dma_id": "DMA-GUL-014", "ts": "bad-ts", "metered_consumption_kl": "700", "night_flow_kl_h": "18", "inflow_kl": "735", "data_quality_flags": "ok"},
        ],
    }
    r = client.post("/api/v1/ingest", json=payload)
    assert r.status_code == 200
    assert r.json()["accepted"] == 0
    assert r.json()["rejected"] == 2


def test_baseline_28d_history_and_mirpur_ambiguity(client):
    client.post("/api/v1/scenarios/reset")
    r = client.get("/api/v1/prioritize")
    assert r.status_code == 200
    decs = r.json()["decisions"]
    assert len(decs) == 8
    assert [d["rank"] for d in decs] == list(range(1, 9))

    ts_res = client.get("/api/v1/dmas/DMA-GUL-014/timeseries").json()["points"]
    assert len([p for p in ts_res if p["is_generated"]]) == 28
    assert len([p for p in ts_res if not p["is_generated"]]) == 4

    with db_session() as conn:
        dmas = fetch_dicts(conn, "SELECT * FROM dmas")
        gaz = fetch_dicts(conn, "SELECT * FROM landmark_gazetteer")
    ambig = CitizenReportRow(report_id="T1", ts="2025-12-01T10:00:00Z", channel="social", text="Mirpur e pani kom", language="en", landmark="Mirpur")
    dma, review, _ = resolve_report_location(ambig, dmas, gaz)
    assert dma is None and review == 1


def test_scenario_a_billing_artifact(client):
    r = client.post("/api/v1/scenarios/A/replay")
    assert r.status_code == 200
    decs = {d["dma_id"]: d for d in r.json()["decisions"]}
    jtr = decs["DMA-JTR-002"]
    assert jtr["pattern"] == "billing_batch_artifact"
    assert jtr["fusion"]["state"] == "billing_artifact"
    assert jtr["fusion"]["auto_dispatch_blocked"] is True


def test_scenario_b_report_flood_conflict(client):
    r = client.post("/api/v1/scenarios/B/replay")
    assert r.status_code == 200
    dhn = {d["dma_id"]: d for d in r.json()["decisions"]}["DMA-DHN-003"]
    assert dhn["fusion"]["state"] == "citizen_vs_scada"
    assert dhn["fusion"]["verification_first"] is True
    assert dhn["fusion"]["review_required"] is True
    assert dhn["fusion"]["confidence"] <= 0.50
    assert dhn["roles"]["citizen"]["raw_report_count"] >= 10
    assert dhn["roles"]["citizen"]["unique_cluster_count"] < dhn["roles"]["citizen"]["raw_report_count"]


def test_scenario_c_caps_and_stacked_bc_and_reset(client):
    r = client.post("/api/v1/scenarios/C/replay")
    assert r.status_code == 200
    decs = {d["dma_id"]: d for d in r.json()["decisions"]}
    assert decs["DMA-GUL-014"]["fusion"]["confidence"] <= CAP_STALE
    assert decs["DMA-MDP-007"]["fusion"]["confidence"] <= CAP_OFFLINE
    assert all(d["fusion"]["confidence_label"] != "HIGH" for d in decs.values())

    bc = client.post("/api/v1/scenarios/B+C/replay")
    assert bc.status_code == 200
    bc_decs = {d["dma_id"]: d for d in bc.json()["decisions"]}
    assert bc_decs["DMA-DHN-003"]["fusion"]["state"] == "citizen_vs_scada"
    assert bc_decs["DMA-GUL-014"]["data_quality"]["pressure"] == "stale"

    rst = client.post("/api/v1/scenarios/reset")
    assert rst.status_code == 200
    rst_decs = {d["dma_id"]: d for d in rst.json()["decisions"]}
    assert rst_decs["DMA-GUL-014"]["data_quality"]["pressure"] == "live"


def test_case_state_machine_and_scenario_e(client):
    client.post("/api/v1/scenarios/reset")
    assert client.get("/api/v1/cases/CASE-GUL-014").json()["status"] == "ASSIGNED"

    # Illegal OPEN -> CLOSED must fail
    bad = client.post("/api/v1/cases/CASE-DHN-003/transition", json={"target_status": "CLOSED"})
    assert bad.status_code == 400

    # Valid transition
    ack = client.post("/api/v1/cases/CASE-GUL-014/transition", json={"target_status": "ACKNOWLEDGED", "actor": "crew_lead"})
    assert ack.status_code == 200
    assert ack.json()["status"] == "ACKNOWLEDGED"

    # Scenario E system closure
    e_res = client.post("/api/v1/scenarios/E/replay")
    assert e_res.status_code == 200
    c_after = client.get("/api/v1/cases/CASE-GUL-014").json()
    assert c_after["status"] == "CLOSED"
    assert c_after["owner"] == "crew_lead_night"
    assert any(ev["event"] == "WO_CLOSED" and ev["actor"] == "system" for ev in c_after["audit_log"])


def test_resilience_role_down_and_bilingual_explainer(client):
    client.post("/api/v1/scenarios/reset")
    f_res = client.post("/api/v1/resilience/fault", json={"citizen_nlp_down": True, "model_down": True})
    assert f_res.status_code == 200
    decs = f_res.json()["decisions"]
    assert all(d["fusion"]["review_required"] is True for d in decs)
    assert all(d["fusion"]["confidence"] <= 0.60 for d in decs)
    assert decs[0]["roles"]["impact"]["ranker_mode"] == "fallback_deterministic"
    assert len(decs[0]["explanation"]["bangla_summary"]) > 10
    client.post("/api/v1/resilience/fault", json={"citizen_nlp_down": False, "model_down": False})
