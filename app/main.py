"""FastAPI Command Server, Observability (/health, /metrics), and Static UI Host."""

import json
import logging
import time
from collections import deque
from contextlib import asynccontextmanager
from typing import Any, Dict, List, Optional

import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from app.config import BASE_DIR, DEFAULT_EVAL_CLOCK, ENABLE_MINILM, SAMPLES_DIR, SCENARIOS_DIR
from app.db import db_session, fetch_dicts, get_runtime_value, init_db, set_runtime_value
from app.ingest import ingest_citizen_reports_rows, ingest_metrics_rows
from app.roles.temporal import _T4_MODEL
from app.scenarios import recompute_all_decisions, replay_scenario, reset_to_baseline
from app.state_machine import IllegalTransitionError, get_case_with_audit, transition_case


logger = logging.getLogger("neurahack.command")
if not logger.handlers:
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(message)s"))
    logger.addHandler(handler)
logger.setLevel(logging.INFO)


def log_event(event_type: str, **fields: Any) -> None:
    safe_fields = {k: v for k, v in fields.items() if k not in ("text", "raw_text", "phone", "name")}
    payload = {"event": event_type, "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **safe_fields}
    logger.info(json.dumps(payload))


METRICS_STATE = {
    "request_count": 0,
    "error_count": 0,
    "scenario_count": 0,
    "role_failures": 0,
    "latencies_ms": deque(maxlen=1000),
}


class IngestRequest(BaseModel):
    source_type: str
    source_name: str = "api_ingest"
    rows: List[Dict[str, Any]]


class TransitionRequest(BaseModel):
    target_status: Optional[str] = None
    event: Optional[str] = None
    actor: str = "operator"
    owner: Optional[str] = None
    next_action: Optional[str] = None
    resolution_code: Optional[str] = None
    notes: Optional[str] = None


class FaultToggleRequest(BaseModel):
    citizen_nlp_down: Optional[bool] = None
    model_down: Optional[bool] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    with db_session() as conn:
        count = conn.execute("SELECT COUNT(*) FROM dmas").fetchone()[0]
        if count == 0:
            reset_to_baseline(conn, samples_dir=SAMPLES_DIR)
            log_event("startup_baseline_loaded", dmas=8)
    yield


app = FastAPI(
    title="NeuraHack 2026 Water Loss & Leak Prioritization Command Platform",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

STATIC_DIR = BASE_DIR / "static"
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.middleware("http")
async def track_observability(request: Request, call_next):
    start = time.perf_counter()
    METRICS_STATE["request_count"] += 1
    try:
        response = await call_next(request)
        if response.status_code >= 500:
            METRICS_STATE["error_count"] += 1
        return response
    except Exception:
        METRICS_STATE["error_count"] += 1
        raise
    finally:
        dur_ms = (time.perf_counter() - start) * 1000.0
        METRICS_STATE["latencies_ms"].append(dur_ms)


@app.get("/", response_class=HTMLResponse)
def serve_ui():
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        return HTMLResponse("<h1>NeuraHack 2026 Command API Running</h1>", status_code=200)
    return HTMLResponse(index_path.read_text(encoding="utf-8"))


@app.get("/health")
def health_check():
    try:
        with db_session() as conn:
            dma_count = conn.execute("SELECT COUNT(*) FROM dmas").fetchone()[0]
            metrics_count = conn.execute("SELECT COUNT(*) FROM dma_metrics").fetchone()[0]
            rejected_count = conn.execute("SELECT COUNT(*) FROM rejected_rows").fetchone()[0]
            sensor_rows = fetch_dicts(conn, "SELECT dma_id, feed_status, last_live_at FROM sensor_status ORDER BY dma_id")
            faults = get_runtime_value(conn, "faults", {"citizen_nlp_down": False, "model_down": False})
            nlp_mode = get_runtime_value(conn, "nlp_mode", "cpu_tfidf_char_wb")
            global_ingest = get_runtime_value(conn, "global_ingest_status", "ok")
            active_scenario = get_runtime_value(conn, "active_scenario", "baseline")
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"Database unavailable: {exc}")

    stale_or_offline = [s["dma_id"] for s in sensor_rows if s["feed_status"] != "live"]
    return {
        "status": "degraded" if (stale_or_offline or faults.get("citizen_nlp_down") or faults.get("model_down")) else "healthy",
        "database": {"connected": True, "dmas": dma_count},
        "ingest": {"metrics_rows": metrics_count, "rejected_rows": rejected_count, "global_status": global_ingest},
        "active_scenario": active_scenario,
        "role_status": {
            "temporal": "degraded_no_t4" if faults.get("model_down") else ("active_with_t4_artifact" if _T4_MODEL.loaded else "active_cpu_statistical"),
            "hydraulic": "active",
            "citizen_nlp": "unavailable" if faults.get("citizen_nlp_down") else "active",
            "ranker": "fallback_deterministic" if faults.get("model_down") else "primary_multi_criteria",
        },
        "nlp_mode": "unavailable" if faults.get("citizen_nlp_down") else nlp_mode,
        "minilm_enabled": ENABLE_MINILM,
        "t4_artifact_loaded": _T4_MODEL.loaded,
        "sensor_freshness": {
            "total_sensors": len(sensor_rows),
            "degraded_dmas": stale_or_offline,
            "sensors": sensor_rows,
        },
    }


@app.get("/metrics")
def get_metrics():
    lats = list(METRICS_STATE["latencies_ms"])
    p50 = round(float(np.percentile(lats, 50)), 2) if lats else 0.0
    p95 = round(float(np.percentile(lats, 95)), 2) if lats else 0.0
    max_lat = round(float(max(lats)), 2) if lats else 0.0

    with db_session() as conn:
        rejected_count = conn.execute("SELECT COUNT(*) FROM rejected_rows").fetchone()[0]
        cases_count = conn.execute("SELECT COUNT(*) FROM cases").fetchone()[0]
        audit_count = conn.execute("SELECT COUNT(*) FROM audit_log").fetchone()[0]

    return {
        "request_count": METRICS_STATE["request_count"],
        "error_count": METRICS_STATE["error_count"],
        "p50_latency_ms": p50,
        "p95_latency_ms": p95,
        "max_latency_ms": max_lat,
        "rejected_ingest_count": rejected_count,
        "scenario_count": METRICS_STATE["scenario_count"],
        "role_failures": METRICS_STATE["role_failures"],
        "cases_total": cases_count,
        "audit_events_total": audit_count,
    }


@app.get("/api/v1/prioritize")
def get_prioritized_queue():
    with db_session() as conn:
        rows = fetch_dicts(
            conn,
            "SELECT decision_json FROM decisions_cache ORDER BY priority DESC, dma_id ASC",
        )
        active_scenario = get_runtime_value(conn, "active_scenario", "baseline")
        eval_clock = get_runtime_value(conn, "eval_clock", DEFAULT_EVAL_CLOCK)
        faults = get_runtime_value(conn, "faults", {"citizen_nlp_down": False, "model_down": False})
        global_ingest = get_runtime_value(conn, "global_ingest_status", "ok")

    decisions = [json.loads(r["decision_json"]) for r in rows]
    decisions.sort(key=lambda d: (d.get("rank", 999), -d.get("priority", 0)))
    return {
        "active_scenario": active_scenario,
        "eval_clock": eval_clock,
        "global_ingest_status": global_ingest,
        "faults": faults,
        "count": len(decisions),
        "decisions": decisions,
    }


@app.post("/api/v1/ingest")
def ingest_data(req: IngestRequest):
    with db_session() as conn:
        dmas = fetch_dicts(conn, "SELECT * FROM dmas")
        valid_dmas = {d["dma_id"] for d in dmas}
        eval_clock = get_runtime_value(conn, "eval_clock", DEFAULT_EVAL_CLOCK)

        if req.source_type == "metrics":
            accepted, rejected = ingest_metrics_rows(
                conn, req.rows, req.source_name, valid_dmas, log_ts=eval_clock
            )
        elif req.source_type == "citizen_reports":
            gazetteer = fetch_dicts(conn, "SELECT * FROM landmark_gazetteer")
            accepted, rejected = ingest_citizen_reports_rows(
                conn, req.rows, req.source_name, dmas, gazetteer, log_ts=eval_clock
            )
        else:
            raise HTTPException(status_code=400, detail=f"Unsupported source_type: {req.source_type}")

        if accepted > 0:
            recompute_all_decisions(conn)

    log_event("api_ingest", source=req.source_name, source_type=req.source_type, accepted=accepted, rejected=rejected)
    return {"accepted": accepted, "rejected": rejected, "source": req.source_name}


@app.post("/api/v1/scenarios/{scenario_id}/replay")
def replay_scenario_endpoint(scenario_id: str):
    try:
        with db_session() as conn:
            res = replay_scenario(conn, scenario_id, samples_dir=SAMPLES_DIR, scenarios_dir=SCENARIOS_DIR)
        METRICS_STATE["scenario_count"] += 1
        log_event("scenario_replay", scenario_id=res["scenario_id"], decisions=len(res["decisions"]))
        return {
            "scenario_id": res["scenario_id"],
            "count": len(res["decisions"]),
            "decisions": res["decisions"],
        }
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


@app.post("/api/v1/scenarios/reset")
def reset_scenario_endpoint():
    with db_session() as conn:
        decisions = reset_to_baseline(conn, samples_dir=SAMPLES_DIR)
    log_event("scenario_reset", decisions=len(decisions))
    return {"scenario_id": "baseline", "count": len(decisions), "decisions": decisions}


@app.post("/api/v1/resilience/fault")
def toggle_faults(req: FaultToggleRequest):
    with db_session() as conn:
        faults = get_runtime_value(conn, "faults", {"citizen_nlp_down": False, "model_down": False})
        if req.citizen_nlp_down is not None:
            faults["citizen_nlp_down"] = req.citizen_nlp_down
        if req.model_down is not None:
            faults["model_down"] = req.model_down
        set_runtime_value(conn, "faults", faults)
        if faults["citizen_nlp_down"] or faults["model_down"]:
            METRICS_STATE["role_failures"] += 1
        decisions = recompute_all_decisions(conn)

    log_event("fault_toggle", **faults)
    return {"faults": faults, "decisions": decisions}


@app.get("/api/v1/cases/{case_id}")
def get_case(case_id: str):
    with db_session() as conn:
        case = get_case_with_audit(conn, case_id)
    if not case:
        raise HTTPException(status_code=404, detail=f"Case {case_id} not found")
    return case


@app.post("/api/v1/cases/{case_id}/transition")
def transition_case_endpoint(case_id: str, req: TransitionRequest):
    with db_session() as conn:
        eval_clock = get_runtime_value(conn, "eval_clock", DEFAULT_EVAL_CLOCK)
        try:
            updated = transition_case(
                conn,
                case_id=case_id,
                target_status=req.target_status,
                event=req.event,
                actor=req.actor,
                owner=req.owner,
                next_action=req.next_action,
                resolution_code=req.resolution_code,
                notes=req.notes,
                timestamp=eval_clock,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        except IllegalTransitionError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        recompute_all_decisions(conn)

    log_event("case_transition", case_id=case_id, status=updated["status"], actor=req.actor)
    return updated


@app.get("/api/v1/dmas/{dma_id}/timeseries")
def get_dma_timeseries(dma_id: str):
    with db_session() as conn:
        rows = fetch_dicts(
            conn,
            """
            SELECT ts, metered_consumption_kl, night_flow_kl_h, inflow_kl,
                   data_quality_flags, is_generated, overlay_timestamp, scenario_id, source
            FROM dma_metrics WHERE dma_id = ? ORDER BY ts ASC, id ASC
            """,
            (dma_id,),
        )
    if not rows:
        raise HTTPException(status_code=404, detail=f"No metrics found for {dma_id}")
    for r in rows:
        r["apparent_loss_kl"] = round(float(r["inflow_kl"]) - float(r["metered_consumption_kl"]), 2)
        r["data_quality_flags"] = json.loads(r["data_quality_flags"])
        r["is_generated"] = bool(r["is_generated"])
    return {"dma_id": dma_id, "points": rows}


@app.get("/api/v1/audit/export")
def export_audit():
    with db_session() as conn:
        cases = fetch_dicts(conn, "SELECT * FROM cases ORDER BY case_id")
        audit = fetch_dicts(conn, "SELECT * FROM audit_log ORDER BY id ASC")
    return {"cases": cases, "audit_log": audit}


@app.get("/api/v1/dashboard")
def get_dashboard_bundle():
    with db_session() as conn:
        decisions_rows = fetch_dicts(conn, "SELECT decision_json FROM decisions_cache")
        decisions = [json.loads(r["decision_json"]) for r in decisions_rows]
        decisions.sort(key=lambda d: (d.get("rank", 999), -d.get("priority", 0)))

        dmas = fetch_dicts(conn, "SELECT * FROM dmas ORDER BY dma_id")
        for d in dmas:
            d["polygon"] = json.loads(d["polygon_json"]) if d.get("polygon_json") else None

        critical_sites = fetch_dicts(conn, "SELECT * FROM critical_sites ORDER BY site_id")
        crews = fetch_dicts(conn, "SELECT * FROM crews ORDER BY crew_id")
        cases = fetch_dicts(conn, "SELECT * FROM cases ORDER BY case_id")
        audit_log = fetch_dicts(conn, "SELECT * FROM audit_log ORDER BY id DESC LIMIT 60")
        rejected_rows = fetch_dicts(conn, "SELECT * FROM rejected_rows ORDER BY id DESC LIMIT 40")

        active_scenario = get_runtime_value(conn, "active_scenario", "baseline")
        eval_clock = get_runtime_value(conn, "eval_clock", DEFAULT_EVAL_CLOCK)
        global_ingest = get_runtime_value(conn, "global_ingest_status", "ok")
        faults = get_runtime_value(conn, "faults", {"citizen_nlp_down": False, "model_down": False})
        nlp_mode = get_runtime_value(conn, "nlp_mode", "cpu_tfidf_char_wb")
        unresolved = get_runtime_value(conn, "unresolved_reports", [])

    return {
        "active_scenario": active_scenario,
        "eval_clock": eval_clock,
        "global_ingest_status": global_ingest,
        "faults": faults,
        "nlp_mode": "unavailable" if faults.get("citizen_nlp_down") else nlp_mode,
        "t4_artifact_loaded": _T4_MODEL.loaded,
        "decisions": decisions,
        "dmas": dmas,
        "critical_sites": critical_sites,
        "crews": crews,
        "cases": cases,
        "audit_log": audit_log,
        "rejected_rows": rejected_rows,
        "unresolved_reports": unresolved,
    }
