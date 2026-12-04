"""Precomputed Decision Pipeline & Idempotent Scenario Replay Engine (Master Plan Sections 32, 40-46)."""

import json
import sqlite3
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

from app.config import DEFAULT_EVAL_CLOCK, SAMPLES_DIR, SCENARIOS_DIR
from app.db import fetch_dicts, get_runtime_value, set_runtime_value
from app.explainer import build_explanation
from app.fusion import fuse_dma_signals
from app.ingest import (
    ingest_citizen_reports_rows,
    ingest_metrics_rows,
    load_baseline_pack,
    read_csv_dicts,
)
from app.roles.citizen import run_citizen_role
from app.roles.hydraulic import run_hydraulic_role
from app.roles.ranker import rank_all_dmas
from app.roles.temporal import run_temporal_role
from app.state_machine import transition_case


def recompute_all_decisions(conn: sqlite3.Connection) -> List[Dict[str, Any]]:
    """
    Recompute all role outputs, fusion policies, ranking, and bound explanations,
    then cache them into SQLite decisions_cache (Master Plan Section 32).
    """
    dmas = fetch_dicts(conn, "SELECT * FROM dmas ORDER BY dma_id")
    metrics = fetch_dicts(conn, "SELECT * FROM dma_metrics ORDER BY ts ASC, id ASC")
    reports = fetch_dicts(conn, "SELECT * FROM citizen_reports ORDER BY ts ASC")
    pressure_events = fetch_dicts(conn, "SELECT * FROM pressure_events ORDER BY ts_start ASC")
    sensor_rows = fetch_dicts(conn, "SELECT * FROM sensor_status")
    work_orders = fetch_dicts(conn, "SELECT * FROM work_orders ORDER BY opened_at ASC")
    critical_sites = fetch_dicts(conn, "SELECT * FROM critical_sites")
    crews = fetch_dicts(conn, "SELECT * FROM crews")

    eval_clock = get_runtime_value(conn, "eval_clock", DEFAULT_EVAL_CLOCK)
    faults = get_runtime_value(conn, "faults", {"citizen_nlp_down": False, "model_down": False})
    citizen_nlp_down = bool(faults.get("citizen_nlp_down", False))
    model_down = bool(faults.get("model_down", False))
    global_ingest_status = get_runtime_value(conn, "global_ingest_status", "ok")

    metrics_by_dma: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for m in metrics:
        metrics_by_dma[m["dma_id"]].append(m)

    pe_by_dma: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for pe in pressure_events:
        pe_by_dma[pe["dma_id"]].append(pe)

    sens_by_dma = {s["dma_id"]: s for s in sensor_rows}

    wo_by_dma: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for wo in work_orders:
        wo_by_dma[wo["dma_id"]].append(wo)

    sites_by_dma: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for cs in critical_sites:
        sites_by_dma[cs["dma_id"]].append(cs)

    temporal_by_dma = run_temporal_role(metrics_by_dma, model_down=model_down)
    hydraulic_by_dma = run_hydraulic_role(
        dmas=dmas,
        pressure_events_by_dma=pe_by_dma,
        sensor_status_by_dma=sens_by_dma,
        work_orders_by_dma=wo_by_dma,
        temporal_by_dma=temporal_by_dma,
        eval_clock=eval_clock,
    )
    citizen_output = run_citizen_role(
        dmas=dmas,
        reports=reports,
        eval_clock=eval_clock,
        citizen_nlp_down=citizen_nlp_down,
    )
    per_dma_citizen = citizen_output["per_dma"]

    fusion_by_dma: Dict[str, Dict[str, Any]] = {}
    for d in dmas:
        dma_id = d["dma_id"]
        fusion_by_dma[dma_id] = fuse_dma_signals(
            dma_id=dma_id,
            temporal=temporal_by_dma[dma_id],
            hydraulic=hydraulic_by_dma[dma_id],
            citizen=per_dma_citizen[dma_id],
            critical_sites=sites_by_dma.get(dma_id, []),
            model_down=model_down,
            global_ingest_status=global_ingest_status,
        )

    ranked = rank_all_dmas(
        dmas=dmas,
        temporal_by_dma=temporal_by_dma,
        hydraulic_by_dma=hydraulic_by_dma,
        citizen_output=citizen_output,
        fusion_by_dma=fusion_by_dma,
        critical_sites_by_dma=sites_by_dma,
        work_orders_by_dma=wo_by_dma,
        crews=crews,
        eval_clock=eval_clock,
        model_down=model_down,
    )

    cases_rows = fetch_dicts(conn, "SELECT * FROM cases")
    cases_by_dma = {c["dma_id"]: c for c in cases_rows}

    conn.execute("DELETE FROM decisions_cache")
    for dec in ranked:
        dma_id = dec["dma_id"]
        dec["explanation"] = build_explanation(dec)
        dec["eval_clock"] = eval_clock
        linked_case = cases_by_dma.get(dma_id)
        if linked_case:
            dec["case_summary"] = {
                "case_id": linked_case["case_id"],
                "status": linked_case["status"],
                "owner": linked_case["owner"],
                "wo_id": linked_case["wo_id"],
            }
        conn.execute(
            "INSERT INTO decisions_cache (dma_id, priority, decision_json, updated_at) VALUES (?, ?, ?, ?)",
            (dma_id, dec["priority"], json.dumps(dec, ensure_ascii=False), eval_clock),
        )

    set_runtime_value(conn, "unresolved_reports", citizen_output.get("unresolved_reports", []))
    set_runtime_value(conn, "nlp_mode", citizen_output.get("nlp_mode", "cpu_tfidf_char_wb"))
    return ranked


def _apply_overlay_a(conn: sqlite3.Connection, scenarios_dir: Path) -> None:
    dmas = fetch_dicts(conn, "SELECT * FROM dmas")
    valid_dmas = {d["dma_id"] for d in dmas}
    rows = read_csv_dicts(scenarios_dir / "scenario_a_billing_spike" / "dma_metrics_overlay.csv")
    ingest_metrics_rows(
        conn, rows, "scenario_a_billing_spike", valid_dmas,
        scenario_id="A", overlay_timestamp="2025-12-02T00:00:00Z", log_ts="2025-12-02T06:00:00Z"
    )
    set_runtime_value(conn, "eval_clock", "2025-12-02T06:00:00Z")


def _apply_overlay_b(conn: sqlite3.Connection, scenarios_dir: Path) -> None:
    dmas = fetch_dicts(conn, "SELECT * FROM dmas")
    valid_dmas = {d["dma_id"] for d in dmas}
    gazetteer = fetch_dicts(conn, "SELECT * FROM landmark_gazetteer")

    burst_rows = read_csv_dicts(scenarios_dir / "scenario_b_report_flood" / "citizen_reports_burst.csv")
    ingest_citizen_reports_rows(
        conn, burst_rows, "scenario_b_report_flood", dmas, gazetteer,
        scenario_id="B", overlay_timestamp="2025-12-01T18:00:00Z", log_ts="2025-12-01T18:00:00Z"
    )
    metric_rows = read_csv_dicts(scenarios_dir / "scenario_b_report_flood" / "dma_metrics_overlay.csv")
    ingest_metrics_rows(
        conn, metric_rows, "scenario_b_report_flood", valid_dmas,
        scenario_id="B", overlay_timestamp="2025-12-01T18:00:00Z", log_ts="2025-12-01T18:00:00Z"
    )
    set_runtime_value(conn, "eval_clock", "2025-12-01T18:00:00Z")


def _apply_overlay_c(conn: sqlite3.Connection, scenarios_dir: Path) -> None:
    json_path = scenarios_dir / "scenario_c_stale_pressure" / "pressure_feed_status.json"
    payload = json.loads(json_path.read_text(encoding="utf-8"))

    set_runtime_value(conn, "global_ingest_status", payload.get("global_ingest_status", "degraded"))

    for s in payload.get("sensors", []):
        conn.execute(
            """
            INSERT OR REPLACE INTO sensor_status (dma_id, sensor_id, feed_status, last_live_at, overlay_timestamp, scenario_id)
            VALUES (?, ?, ?, ?, '2025-12-01T18:00:00Z', 'C')
            """,
            (s["dma_id"], s["sensor_id"], s["feed_status"], s["last_live_at"]),
        )
        conn.execute(
            "UPDATE pressure_events SET feed_status = ? WHERE dma_id = ?",
            (s["feed_status"], s["dma_id"]),
        )

    for ov in payload.get("dma_metric_overlay", []):
        dma_id = ov["dma_id"]
        last_obs = conn.execute(
            "SELECT id, data_quality_flags FROM dma_metrics WHERE dma_id = ? AND is_generated = 0 ORDER BY ts DESC, id DESC LIMIT 1",
            (dma_id,),
        ).fetchone()
        if last_obs:
            existing_flags = json.loads(last_obs["data_quality_flags"])
            merged_flags = list(dict.fromkeys([f for f in existing_flags if f != "ok"] + ov["data_quality_flags"]))
            conn.execute(
                """
                UPDATE dma_metrics
                SET data_quality_flags = ?, overlay_timestamp = ?, scenario_id = 'C'
                WHERE id = ?
                """,
                (json.dumps(merged_flags), ov["ts"], last_obs["id"]),
            )
    set_runtime_value(conn, "eval_clock", "2025-12-01T18:00:00Z")


def _apply_overlay_d(conn: sqlite3.Connection, scenarios_dir: Path) -> None:
    dmas = fetch_dicts(conn, "SELECT * FROM dmas")
    valid_dmas = {d["dma_id"] for d in dmas}
    rows = read_csv_dicts(scenarios_dir / "scenario_d_combined_stress" / "dma_metrics_overlay.csv")
    ingest_metrics_rows(
        conn, rows, "scenario_d_combined_stress", valid_dmas,
        scenario_id="D", overlay_timestamp="2025-12-03T00:00:00Z", log_ts="2025-12-03T12:00:00Z"
    )
    set_runtime_value(conn, "eval_clock", "2025-12-03T12:00:00Z")


def _apply_overlay_e(conn: sqlite3.Connection, scenarios_dir: Path) -> None:
    dmas = fetch_dicts(conn, "SELECT * FROM dmas")
    valid_dmas = {d["dma_id"] for d in dmas}

    wo_update = json.loads((scenarios_dir / "scenario_e_case_closure" / "work_order_update.json").read_text(encoding="utf-8"))
    wo_id = wo_update["wo_id"]
    existing_wo = conn.execute("SELECT * FROM work_orders WHERE wo_id = ?", (wo_id,)).fetchone()
    if existing_wo:
        conn.execute(
            """
            UPDATE work_orders
            SET status = ?, closed_at = ?, resolution_code = ?, notes = ?
            WHERE wo_id = ?
            """,
            (
                wo_update["status"],
                wo_update.get("closed_at"),
                wo_update.get("resolution_code"),
                wo_update.get("notes"),
                wo_id,
            ),
        )
        linked_case = conn.execute("SELECT case_id, status FROM cases WHERE wo_id = ?", (wo_id,)).fetchone()
        if linked_case and linked_case["status"] != "CLOSED":
            transition_case(
                conn,
                case_id=linked_case["case_id"],
                event="wo_closed",
                actor="system",
                resolution_code=wo_update.get("resolution_code"),
                notes=wo_update.get("notes"),
                closed_at=wo_update.get("closed_at"),
                timestamp=wo_update.get("closed_at") or "2025-12-01T20:15:00Z",
            )

    norm_rows = read_csv_dicts(scenarios_dir / "scenario_e_case_closure" / "dma_metrics_normalize.csv")
    ingest_metrics_rows(
        conn, norm_rows, "scenario_e_case_closure", valid_dmas,
        scenario_id="E", overlay_timestamp="2025-12-02T00:00:00Z", log_ts="2025-12-02T06:00:00Z"
    )
    set_runtime_value(conn, "eval_clock", "2025-12-02T06:00:00Z")


def reset_to_baseline(
    conn: sqlite3.Connection,
    samples_dir: Path = SAMPLES_DIR,
) -> List[Dict[str, Any]]:
    load_baseline_pack(conn, samples_dir=samples_dir)
    return recompute_all_decisions(conn)


def replay_scenario(
    conn: sqlite3.Connection,
    scenario_id: str,
    samples_dir: Path = SAMPLES_DIR,
    scenarios_dir: Path = SCENARIOS_DIR,
) -> Dict[str, Any]:
    """
    Deterministic, idempotent scenario replay from pristine baseline (Master Plan Sections 40-41).
    Supports: A, B, C, B+C (or BC), D, E, RESET.
    """
    sid = scenario_id.strip().upper().replace(" ", "")
    if sid in ("RESET", "BASELINE"):
        ranked = reset_to_baseline(conn, samples_dir=samples_dir)
        return {"scenario_id": "baseline", "decisions": ranked}

    current_active = get_runtime_value(conn, "active_scenario", "baseline")
    if not (sid == "E" and current_active == "baseline"):
        load_baseline_pack(conn, samples_dir=samples_dir)

    if sid == "A":
        _apply_overlay_a(conn, scenarios_dir)
        label = "A"
    elif sid == "B":
        _apply_overlay_b(conn, scenarios_dir)
        label = "B"
    elif sid == "C":
        _apply_overlay_c(conn, scenarios_dir)
        label = "C"
    elif sid in ("B+C", "BC"):
        _apply_overlay_b(conn, scenarios_dir)
        _apply_overlay_c(conn, scenarios_dir)
        label = "B+C"
    elif sid == "D":
        _apply_overlay_d(conn, scenarios_dir)
        label = "D"
    elif sid == "E":
        _apply_overlay_e(conn, scenarios_dir)
        label = "E"
    else:
        raise ValueError(f"Unsupported scenario_id: {scenario_id}")

    set_runtime_value(conn, "active_scenario", label)
    ranked = recompute_all_decisions(conn)
    return {"scenario_id": label, "decisions": ranked}
