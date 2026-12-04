"""Schema-strict data ingestion, validation, geo-resolution, and 28-day baseline extension."""

import csv
import hashlib
import json
import math
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from pydantic import BaseModel, Field, field_validator

from app.config import (
    ALLOWED_CHANNELS,
    ALLOWED_FEED_STATUSES,
    ALLOWED_LANGUAGES,
    ALLOWED_QUALITY_FLAGS,
    ALLOWED_SEVERITIES,
    ALLOWED_WO_STATUSES,
    ALLOWED_WO_TYPES,
    DEFAULT_EVAL_CLOCK,
    SAMPLES_DIR,
)
from app.db import clear_all_tables, fetch_dicts, set_runtime_value


def clean_null(val: Any) -> Optional[str]:
    if val is None:
        return None
    s = str(val).strip()
    if s == "" or s.lower() in ("null", "none", "nan"):
        return None
    return s


def parse_utc_ts(val: Any) -> datetime:
    s = clean_null(val)
    if not s:
        raise ValueError("empty timestamp")
    try:
        if s.endswith("Z"):
            s = s[:-1] + "+00:00"
        dt = datetime.fromisoformat(s)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except Exception as exc:
        raise ValueError(f"invalid timestamp: {val}") from exc


def format_utc_ts(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_flags(raw: Any) -> List[str]:
    if isinstance(raw, list):
        tokens = [str(t).strip() for t in raw if str(t).strip()]
    else:
        s = clean_null(raw)
        if not s:
            return []
        tokens = [t.strip() for t in s.split("|") if t.strip()]
    for tok in tokens:
        if tok not in ALLOWED_QUALITY_FLAGS:
            raise ValueError(f"invalid_flag:{tok}")
    return tokens


class DmaMasterRow(BaseModel):
    dma_id: str = Field(pattern=r"^DMA-[A-Z]{3}-[0-9]{3}$")
    name: str
    zone_code: str
    centroid_lat: float
    centroid_lon: float
    population_est: int = Field(default=0, ge=0)
    pipe_km_est: float = Field(default=0.0, ge=0.0)
    parent_dma_id: Optional[str] = None


class DmaMetricRow(BaseModel):
    dma_id: str = Field(pattern=r"^DMA-[A-Z]{3}-[0-9]{3}$")
    ts: str
    metered_consumption_kl: float = Field(ge=0.0)
    night_flow_kl_h: float = Field(ge=0.0)
    inflow_kl: float = Field(ge=0.0)
    data_quality_flags: List[str] = Field(min_length=1)

    @field_validator("ts")
    @classmethod
    def check_ts(cls, v: str) -> str:
        return format_utc_ts(parse_utc_ts(v))

    @field_validator("data_quality_flags", mode="before")
    @classmethod
    def check_flags(cls, v: Any) -> List[str]:
        flags = parse_flags(v)
        if not flags:
            raise ValueError("invalid_flag:empty")
        return flags


class CitizenReportRow(BaseModel):
    report_id: str
    ts: str
    channel: str
    text: str = Field(max_length=2000)
    language: str
    landmark: Optional[str] = None
    dma_id_hint: Optional[str] = None
    lat: Optional[float] = None
    lon: Optional[float] = None
    duplicate_of: Optional[str] = None

    @field_validator("ts")
    @classmethod
    def check_ts(cls, v: str) -> str:
        return format_utc_ts(parse_utc_ts(v))

    @field_validator("channel")
    @classmethod
    def check_channel(cls, v: str) -> str:
        if v not in ALLOWED_CHANNELS:
            raise ValueError(f"invalid_channel:{v}")
        return v

    @field_validator("language")
    @classmethod
    def check_language(cls, v: str) -> str:
        if v not in ALLOWED_LANGUAGES:
            raise ValueError(f"invalid_language:{v}")
        return v


class PressureEventRow(BaseModel):
    event_id: str
    dma_id: str
    ts_start: str
    ts_end: Optional[str] = None
    severity: str
    pressure_kpa: float
    sensor_id: Optional[str] = None
    feed_status: str = "live"

    @field_validator("ts_start")
    @classmethod
    def check_ts_start(cls, v: str) -> str:
        return format_utc_ts(parse_utc_ts(v))

    @field_validator("ts_end")
    @classmethod
    def check_ts_end(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return None
        return format_utc_ts(parse_utc_ts(v))

    @field_validator("severity")
    @classmethod
    def check_severity(cls, v: str) -> str:
        if v not in ALLOWED_SEVERITIES:
            raise ValueError(f"invalid_severity:{v}")
        return v

    @field_validator("feed_status")
    @classmethod
    def check_feed_status(cls, v: str) -> str:
        if v not in ALLOWED_FEED_STATUSES:
            raise ValueError(f"invalid_feed_status:{v}")
        return v


class WorkOrderRow(BaseModel):
    wo_id: str
    dma_id: str
    opened_at: str
    type: str
    status: str
    priority_hint: Optional[str] = None
    sla_hours_remaining: Optional[float] = None
    assignee_role: Optional[str] = None
    closed_at: Optional[str] = None
    resolution_code: Optional[str] = None
    notes: Optional[str] = None

    @field_validator("opened_at")
    @classmethod
    def check_opened(cls, v: str) -> str:
        return format_utc_ts(parse_utc_ts(v))

    @field_validator("type")
    @classmethod
    def check_type(cls, v: str) -> str:
        if v not in ALLOWED_WO_TYPES:
            raise ValueError(f"invalid_wo_type:{v}")
        return v

    @field_validator("status")
    @classmethod
    def check_status(cls, v: str) -> str:
        if v not in ALLOWED_WO_STATUSES:
            raise ValueError(f"invalid_wo_status:{v}")
        return v


def classify_metric_rejection(raw_row: Dict[str, Any], valid_dmas: set[str], exc: Exception) -> str:
    dma_id = clean_null(raw_row.get("dma_id"))
    if not dma_id:
        return "missing_required_id"
    if valid_dmas and dma_id not in valid_dmas:
        return "unknown_dma"
    ts_val = clean_null(raw_row.get("ts"))
    try:
        parse_utc_ts(ts_val)
    except Exception:
        return "invalid_timestamp"
    for num_col in ("metered_consumption_kl", "night_flow_kl_h", "inflow_kl"):
        v = clean_null(raw_row.get(num_col))
        if v is None:
            return "non_numeric_value"
        try:
            f = float(v)
        except ValueError:
            return "non_numeric_value"
        if f < 0:
            return "negative_value"
    try:
        flags = parse_flags(raw_row.get("data_quality_flags"))
        if not flags:
            return "invalid_flag"
    except Exception:
        return "invalid_flag"
    return f"schema_validation_error:{type(exc).__name__}"


def read_csv_dicts(path: Path) -> List[Dict[str, str]]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def point_in_polygon(lon: float, lat: float, polygon_coords: List[List[float]]) -> bool:
    inside = False
    n = len(polygon_coords)
    if n < 3:
        return False
    j = n - 1
    for i in range(n):
        xi, yi = polygon_coords[i][0], polygon_coords[i][1]
        xj, yj = polygon_coords[j][0], polygon_coords[j][1]
        intersect = ((yi > lat) != (yj > lat)) and (
            lon < (xj - xi) * (lat - yi) / ((yj - yi) if (yj - yi) != 0 else 1e-12) + xi
        )
        if intersect:
            inside = not inside
        j = i
    return inside


def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2 * r * math.asin(math.sqrt(a))


def resolve_report_location(
    report: CitizenReportRow,
    dmas: List[Dict[str, Any]],
    gazetteer: List[Dict[str, Any]],
) -> Tuple[Optional[str], int, str]:
    """
    Resolve DMA strictly in order (Master Plan Sections 10 & 25):
    valid dma_id_hint -> coordinates/polygon -> landmark gazetteer -> text/alias -> unresolved
    """
    valid_ids = {d["dma_id"] for d in dmas}

    if report.dma_id_hint and report.dma_id_hint in valid_ids:
        return report.dma_id_hint, 0, "dma_id_hint"

    if report.lat is not None and report.lon is not None:
        for d in dmas:
            poly_str = d.get("polygon_json")
            if poly_str:
                try:
                    geom = json.loads(poly_str)
                    rings = geom.get("coordinates", [])
                    if rings and point_in_polygon(report.lon, report.lat, rings[0]):
                        return d["dma_id"], 0, "polygon"
                except Exception:
                    pass
        nearest_dma = None
        nearest_dist = 9999.0
        for d in dmas:
            dist = haversine_km(report.lat, report.lon, d["centroid_lat"], d["centroid_lon"])
            if dist < nearest_dist:
                nearest_dist = dist
                nearest_dma = d["dma_id"]
        if nearest_dma and nearest_dist <= 1.5:
            return nearest_dma, 0, "nearest_centroid"

    def match_gazetteer(needle: str) -> set[str]:
        low = needle.lower().strip()
        if not low:
            return set()
        if low in ("mirpur", "মিরপুর"):
            return {"DMA-MDP-007", "DMA-MDP-019"}
        hits = set()
        for g in gazetteer:
            terms = [g["landmark"]] + [a.strip() for a in g["aliases"].split("|") if a.strip()]
            for term in terms:
                tl = term.lower()
                if tl == low or (len(tl) >= 4 and tl in low):
                    hits.add(g["dma_id"])
                    break
        return hits

    if report.landmark:
        lm_hits = match_gazetteer(report.landmark)
        if len(lm_hits) == 1:
            return next(iter(lm_hits)), 0, "landmark_gazetteer"
        if len(lm_hits) > 1:
            return None, 1, "ambiguous_landmark"

    txt_low = report.text.lower()
    if ("mirpur" in txt_low or "মিরপুর" in txt_low) and not any(
        tok in txt_low for tok in ("10", "১০", "12", "১২", "pallabi", "পল্লবী")
    ):
        return None, 1, "ambiguous_text"

    txt_hits = match_gazetteer(report.text)
    if len(txt_hits) == 1:
        return next(iter(txt_hits)), 0, "text_alias"
    if len(txt_hits) > 1:
        return None, 1, "ambiguous_text"

    return None, 1, "unresolved"


def log_rejected_row(
    conn: sqlite3.Connection,
    source: str,
    row_number: int,
    row_data: Dict[str, Any],
    reason_code: str,
    ts: str,
) -> None:
    conn.execute(
        """
        INSERT INTO rejected_rows (source, row_number, row_data, reason_code, timestamp)
        VALUES (?, ?, ?, ?, ?)
        """,
        (source, row_number, json.dumps(row_data, ensure_ascii=False), reason_code, ts),
    )


def ingest_metrics_rows(
    conn: sqlite3.Connection,
    rows: List[Dict[str, Any]],
    source: str,
    valid_dmas: set[str],
    scenario_id: str = "baseline",
    overlay_timestamp: Optional[str] = None,
    log_ts: str = DEFAULT_EVAL_CLOCK,
) -> Tuple[int, int]:
    accepted = 0
    rejected = 0
    for idx, raw in enumerate(rows, start=1):
        dma_id = clean_null(raw.get("dma_id"))
        if dma_id and valid_dmas and dma_id not in valid_dmas:
            log_rejected_row(conn, source, idx, raw, "unknown_dma", log_ts)
            rejected += 1
            continue
        payload = {
            "dma_id": dma_id or "",
            "ts": clean_null(raw.get("ts")) or "",
            "metered_consumption_kl": clean_null(raw.get("metered_consumption_kl")),
            "night_flow_kl_h": clean_null(raw.get("night_flow_kl_h")),
            "inflow_kl": clean_null(raw.get("inflow_kl")),
            "data_quality_flags": clean_null(raw.get("data_quality_flags")) or "",
        }
        try:
            parsed = DmaMetricRow(**payload)
        except Exception as exc:
            reason = classify_metric_rejection(raw, valid_dmas, exc)
            log_rejected_row(conn, source, idx, raw, reason, log_ts)
            rejected += 1
            continue

        conn.execute(
            """
            INSERT INTO dma_metrics (
                dma_id, ts, metered_consumption_kl, night_flow_kl_h, inflow_kl,
                data_quality_flags, is_generated, scenario_id, overlay_timestamp, source
            ) VALUES (?, ?, ?, ?, ?, ?, 0, ?, ?, ?)
            """,
            (
                parsed.dma_id,
                parsed.ts,
                parsed.metered_consumption_kl,
                parsed.night_flow_kl_h,
                parsed.inflow_kl,
                json.dumps(parsed.data_quality_flags),
                scenario_id,
                overlay_timestamp,
                source,
            ),
        )
        gt = clean_null(raw.get("ground_truth_tag"))
        if gt:
            conn.execute(
                """
                INSERT INTO offline_ground_truth (dma_id, ts, ground_truth_tag, source)
                VALUES (?, ?, ?, ?)
                """,
                (parsed.dma_id, parsed.ts, gt, source),
            )
        accepted += 1
    return accepted, rejected


def ingest_citizen_reports_rows(
    conn: sqlite3.Connection,
    rows: List[Dict[str, Any]],
    source: str,
    dmas: List[Dict[str, Any]],
    gazetteer: List[Dict[str, Any]],
    scenario_id: str = "baseline",
    overlay_timestamp: Optional[str] = None,
    log_ts: str = DEFAULT_EVAL_CLOCK,
) -> Tuple[int, int]:
    accepted = 0
    rejected = 0
    for idx, raw in enumerate(rows, start=1):
        rid = clean_null(raw.get("report_id"))
        if not rid:
            log_rejected_row(conn, source, idx, raw, "missing_required_id", log_ts)
            rejected += 1
            continue
        payload = {
            "report_id": rid,
            "ts": clean_null(raw.get("ts")) or "",
            "channel": clean_null(raw.get("channel")) or "",
            "text": clean_null(raw.get("text")) or "",
            "language": clean_null(raw.get("language")) or "",
            "landmark": clean_null(raw.get("landmark")),
            "dma_id_hint": clean_null(raw.get("dma_id_hint")),
            "lat": float(clean_null(raw.get("lat"))) if clean_null(raw.get("lat")) else None,
            "lon": float(clean_null(raw.get("lon"))) if clean_null(raw.get("lon")) else None,
            "duplicate_of": clean_null(raw.get("duplicate_of")),
        }
        try:
            parsed = CitizenReportRow(**payload)
        except Exception as exc:
            log_rejected_row(conn, source, idx, raw, f"invalid_report:{type(exc).__name__}", log_ts)
            rejected += 1
            continue

        resolved_dma, needs_review, method = resolve_report_location(parsed, dmas, gazetteer)
        conn.execute(
            """
            INSERT OR REPLACE INTO citizen_reports (
                report_id, ts, channel, text, language, landmark, dma_id_hint,
                lat, lon, duplicate_of, resolved_dma_id, needs_geo_review,
                resolution_method, scenario_id, overlay_timestamp, source
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                parsed.report_id,
                parsed.ts,
                parsed.channel,
                parsed.text,
                parsed.language,
                parsed.landmark,
                parsed.dma_id_hint,
                parsed.lat,
                parsed.lon,
                parsed.duplicate_of,
                resolved_dma,
                needs_review,
                method,
                scenario_id,
                overlay_timestamp,
                source,
            ),
        )
        accepted += 1
    return accepted, rejected


def extend_28_day_baseline(conn: sqlite3.Connection) -> Dict[str, Dict[str, Any]]:
    """
    Generate a backward 28-day healthy historical baseline per DMA without contaminating
    with leaky/event rows or touching original starter rows.
    """
    dmas = fetch_dicts(conn, "SELECT dma_id FROM dmas ORDER BY dma_id")
    quality_summary: Dict[str, Dict[str, Any]] = {}

    for d in dmas:
        dma_id = d["dma_id"]
        obs_rows = fetch_dicts(
            conn,
            "SELECT * FROM dma_metrics WHERE dma_id = ? AND is_generated = 0 ORDER BY ts ASC",
            (dma_id,),
        )
        if not obs_rows:
            continue

        healthy_anchor = obs_rows[0]
        for row in obs_rows:
            flags = json.loads(row["data_quality_flags"])
            apparent = row["inflow_kl"] - row["metered_consumption_kl"]
            if "billing_batch" not in flags and apparent >= 0:
                healthy_anchor = row
                break

        anchor_dt = parse_utc_ts(healthy_anchor["ts"])
        seed = int(hashlib.sha256(dma_id.encode("utf-8")).hexdigest()[:8], 16)
        rng = np.random.default_rng(seed)

        base_metered = float(healthy_anchor["metered_consumption_kl"])
        base_nf = float(healthy_anchor["night_flow_kl_h"])
        base_inflow = float(healthy_anchor["inflow_kl"])

        gen_days = 28
        for day_offset in range(gen_days, 0, -1):
            dt = anchor_dt - timedelta(days=day_offset)
            is_weekend = dt.weekday() in (4, 5)
            demand_mult = (0.985 if is_weekend else 1.005) + float(rng.normal(0.0, 0.012))
            nf_mult = 1.0 + float(rng.normal(0.0, 0.015))

            metered = round(max(10.0, base_metered * demand_mult), 2)
            healthy_loss = max(5.0, base_inflow - base_metered) * (1.0 + float(rng.normal(0.0, 0.05)))
            inflow = round(metered + healthy_loss, 2)
            nf = round(min(inflow / 24.0 * 0.92, max(1.0, base_nf * nf_mult)), 2)

            conn.execute(
                """
                INSERT INTO dma_metrics (
                    dma_id, ts, metered_consumption_kl, night_flow_kl_h, inflow_kl,
                    data_quality_flags, is_generated, scenario_id, source
                ) VALUES (?, ?, ?, ?, ?, ?, 1, 'baseline', 'synthetic_28d_extension')
                """,
                (dma_id, format_utc_ts(dt), metered, nf, inflow, json.dumps(["ok"]),),
            )

        observed_count = len(obs_rows)
        if observed_count >= 20:
            bq = "high"
        elif observed_count >= 3:
            bq = "medium"
        else:
            bq = "limited"

        conn.execute(
            """
            UPDATE dma_metrics
            SET observed_days = ?, generated_days = ?, baseline_quality = ?
            WHERE dma_id = ?
            """,
            (observed_count, gen_days, bq, dma_id),
        )
        quality_summary[dma_id] = {
            "observed_days": observed_count,
            "generated_days": gen_days,
            "baseline_quality": bq,
        }

    return quality_summary


def seed_initial_cases(conn: sqlite3.Connection) -> None:
    """
    Seed cases from work_orders and DMA master.
    Main demo case CASE-GUL-014 (WO-8831) is seeded as ASSIGNED so live demo
    can step through ASSIGNED -> ACKNOWLEDGED -> IN_PROGRESS -> RESOLVED (Section 38).
    """
    dmas = fetch_dicts(conn, "SELECT dma_id FROM dmas ORDER BY dma_id")
    work_orders = fetch_dicts(conn, "SELECT * FROM work_orders ORDER BY opened_at ASC")
    wo_by_dma = {}
    for wo in work_orders:
        if wo["dma_id"] not in wo_by_dma:
            wo_by_dma[wo["dma_id"]] = wo

    for d in dmas:
        dma_id = d["dma_id"]
        suffix = dma_id.replace("DMA-", "")
        case_id = f"CASE-{suffix}"
        wo = wo_by_dma.get(dma_id)

        if dma_id == "DMA-GUL-014" and wo:
            conn.execute(
                """
                INSERT INTO cases (case_id, dma_id, wo_id, status, owner, next_action, created_at, updated_at, notes)
                VALUES (?, ?, ?, 'ASSIGNED', 'crew_lead_night', 'acoustic_verification', ?, ?, ?)
                """,
                (
                    case_id,
                    dma_id,
                    wo["wo_id"],
                    wo["opened_at"],
                    DEFAULT_EVAL_CLOCK,
                    "Seeded operational case linked to WO-8831 for night acoustic verification.",
                ),
            )
            conn.execute(
                "INSERT INTO audit_log (case_id, event, actor, timestamp, metadata) VALUES (?, 'CREATE', 'system', ?, ?)",
                (case_id, wo["opened_at"], json.dumps({"wo_id": wo["wo_id"]})),
            )
            conn.execute(
                "INSERT INTO audit_log (case_id, event, actor, timestamp, metadata) VALUES (?, 'ASSIGN', 'coordinator', ?, ?)",
                (
                    case_id,
                    DEFAULT_EVAL_CLOCK,
                    json.dumps({"owner": "crew_lead_night", "crew_id": "CREW-N1"}),
                ),
            )
        elif dma_id == "DMA-MDP-007" and wo:
            conn.execute(
                """
                INSERT INTO cases (case_id, dma_id, wo_id, status, owner, next_action, created_at, updated_at, notes)
                VALUES (?, ?, ?, 'ASSIGNED', 'zone_engineer_mirpur', 'pressure_and_acoustic_check', ?, ?, ?)
                """,
                (
                    case_id,
                    dma_id,
                    wo["wo_id"],
                    wo["opened_at"],
                    DEFAULT_EVAL_CLOCK,
                    "Active Mirpur-10 pressure survey case.",
                ),
            )
            conn.execute(
                "INSERT INTO audit_log (case_id, event, actor, timestamp, metadata) VALUES (?, 'CREATE', 'system', ?, ?)",
                (case_id, wo["opened_at"], json.dumps({"wo_id": wo["wo_id"]})),
            )
            conn.execute(
                "INSERT INTO audit_log (case_id, event, actor, timestamp, metadata) VALUES (?, 'ASSIGN', 'coordinator', ?, ?)",
                (case_id, DEFAULT_EVAL_CLOCK, json.dumps({"owner": "zone_engineer_mirpur"})),
            )
        else:
            created = wo["opened_at"] if wo else DEFAULT_EVAL_CLOCK
            wo_id = wo["wo_id"] if wo else None
            conn.execute(
                """
                INSERT INTO cases (case_id, dma_id, wo_id, status, owner, next_action, created_at, updated_at, notes)
                VALUES (?, ?, ?, 'OPEN', NULL, 'monitor_and_triage', ?, ?, ?)
                """,
                (case_id, dma_id, wo_id, created, DEFAULT_EVAL_CLOCK, "Baseline case initialized."),
            )
            conn.execute(
                "INSERT INTO audit_log (case_id, event, actor, timestamp, metadata) VALUES (?, 'CREATE', 'system', ?, ?)",
                (case_id, created, json.dumps({"wo_id": wo_id})),
            )


def load_baseline_pack(conn: sqlite3.Connection, samples_dir: Path = SAMPLES_DIR) -> Dict[str, Any]:
    """Full pristine load of samples/ + invalid_ingest.csv validation + 28d backward baseline + seeded cases."""
    clear_all_tables(conn)

    polygons_by_dma: Dict[str, str] = {}
    geojson_path = samples_dir / "dma_boundaries.geojson"
    if geojson_path.exists():
        gj = json.loads(geojson_path.read_text(encoding="utf-8"))
        for feat in gj.get("features", []):
            dma_id = feat.get("properties", {}).get("dma_id")
            if dma_id and feat.get("geometry"):
                polygons_by_dma[dma_id] = json.dumps(feat["geometry"])

    for idx, raw in enumerate(read_csv_dicts(samples_dir / "dma_master.csv"), start=1):
        try:
            row = DmaMasterRow(
                dma_id=clean_null(raw.get("dma_id")) or "",
                name=clean_null(raw.get("name")) or "",
                zone_code=clean_null(raw.get("zone_code")) or "",
                centroid_lat=float(raw["centroid_lat"]),
                centroid_lon=float(raw["centroid_lon"]),
                population_est=int(raw["population_est"]) if clean_null(raw.get("population_est")) else 0,
                pipe_km_est=float(raw["pipe_km_est"]) if clean_null(raw.get("pipe_km_est")) else 0.0,
                parent_dma_id=clean_null(raw.get("parent_dma_id")),
            )
            conn.execute(
                """
                INSERT INTO dmas (dma_id, name, zone_code, centroid_lat, centroid_lon,
                                  population_est, pipe_km_est, parent_dma_id, polygon_json)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    row.dma_id,
                    row.name,
                    row.zone_code,
                    row.centroid_lat,
                    row.centroid_lon,
                    row.population_est,
                    row.pipe_km_est,
                    row.parent_dma_id,
                    polygons_by_dma.get(row.dma_id),
                ),
            )
        except Exception as exc:
            log_rejected_row(conn, "dma_master.csv", idx, raw, f"invalid_master:{type(exc).__name__}", DEFAULT_EVAL_CLOCK)

    dmas = fetch_dicts(conn, "SELECT * FROM dmas ORDER BY dma_id")
    valid_dmas = {d["dma_id"] for d in dmas}

    for raw in read_csv_dicts(samples_dir / "landmark_gazetteer.csv"):
        conn.execute(
            """
            INSERT INTO landmark_gazetteer (landmark_id, landmark, aliases, dma_id, lat, lon)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                raw["landmark_id"],
                raw["landmark"],
                raw["aliases"],
                raw["dma_id"],
                float(raw["lat"]),
                float(raw["lon"]),
            ),
        )
    gazetteer = fetch_dicts(conn, "SELECT * FROM landmark_gazetteer")

    for raw in read_csv_dicts(samples_dir / "critical_sites.csv"):
        conn.execute(
            "INSERT INTO critical_sites (site_id, name, site_type, dma_id, lat, lon) VALUES (?, ?, ?, ?, ?, ?)",
            (raw["site_id"], raw["name"], raw["site_type"], raw["dma_id"], float(raw["lat"]), float(raw["lon"])),
        )

    for raw in read_csv_dicts(samples_dir / "crews.csv"):
        conn.execute(
            """
            INSERT INTO crews (crew_id, crew_name, crew_type, assignee_role, shift, shift_start,
                               shift_end, status, base_zone_code, max_jobs_per_shift)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                raw["crew_id"],
                raw["crew_name"],
                raw["crew_type"],
                clean_null(raw.get("assignee_role")),
                raw["shift"],
                format_utc_ts(parse_utc_ts(raw["shift_start"])),
                format_utc_ts(parse_utc_ts(raw["shift_end"])),
                raw["status"],
                clean_null(raw.get("base_zone_code")),
                int(raw["max_jobs_per_shift"]),
            ),
        )

    for idx, raw in enumerate(read_csv_dicts(samples_dir / "pressure_events.csv"), start=1):
        try:
            pe = PressureEventRow(
                event_id=raw["event_id"],
                dma_id=raw["dma_id"],
                ts_start=raw["ts_start"],
                ts_end=clean_null(raw.get("ts_end")),
                severity=raw["severity"],
                pressure_kpa=float(raw["pressure_kpa"]),
                sensor_id=clean_null(raw.get("sensor_id")),
                feed_status=clean_null(raw.get("feed_status")) or "live",
            )
            conn.execute(
                """
                INSERT INTO pressure_events (event_id, dma_id, ts_start, ts_end, severity, pressure_kpa, sensor_id, feed_status)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (pe.event_id, pe.dma_id, pe.ts_start, pe.ts_end, pe.severity, pe.pressure_kpa, pe.sensor_id, pe.feed_status),
            )
            conn.execute(
                """
                INSERT OR REPLACE INTO sensor_status (dma_id, sensor_id, feed_status, last_live_at, overlay_timestamp, scenario_id)
                VALUES (?, ?, ?, ?, NULL, 'baseline')
                """,
                (pe.dma_id, pe.sensor_id, pe.feed_status, DEFAULT_EVAL_CLOCK),
            )
        except Exception as exc:
            log_rejected_row(conn, "pressure_events.csv", idx, raw, f"invalid_pressure:{type(exc).__name__}", DEFAULT_EVAL_CLOCK)

    for dma_id in valid_dmas:
        exists = conn.execute("SELECT 1 FROM sensor_status WHERE dma_id = ?", (dma_id,)).fetchone()
        if not exists:
            conn.execute(
                """
                INSERT INTO sensor_status (dma_id, sensor_id, feed_status, last_live_at, overlay_timestamp, scenario_id)
                VALUES (?, ?, 'live', ?, NULL, 'baseline')
                """,
                (dma_id, f"SNS-{dma_id.replace('DMA-', '')}", DEFAULT_EVAL_CLOCK),
            )

    for idx, raw in enumerate(read_csv_dicts(samples_dir / "work_orders.csv"), start=1):
        try:
            wo = WorkOrderRow(
                wo_id=raw["wo_id"],
                dma_id=raw["dma_id"],
                opened_at=raw["opened_at"],
                type=raw["type"],
                status=raw["status"],
                priority_hint=clean_null(raw.get("priority_hint")),
                sla_hours_remaining=float(raw["sla_hours_remaining"]) if clean_null(raw.get("sla_hours_remaining")) else None,
                assignee_role=clean_null(raw.get("assignee_role")),
                closed_at=clean_null(raw.get("closed_at")),
                resolution_code=clean_null(raw.get("resolution_code")),
                notes=clean_null(raw.get("notes")),
            )
            conn.execute(
                """
                INSERT INTO work_orders (wo_id, dma_id, opened_at, type, status, priority_hint,
                                         sla_hours_remaining, assignee_role, closed_at, resolution_code, notes)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    wo.wo_id,
                    wo.dma_id,
                    wo.opened_at,
                    wo.type,
                    wo.status,
                    wo.priority_hint,
                    wo.sla_hours_remaining,
                    wo.assignee_role,
                    wo.closed_at,
                    wo.resolution_code,
                    wo.notes,
                ),
            )
        except Exception as exc:
            log_rejected_row(conn, "work_orders.csv", idx, raw, f"invalid_wo:{type(exc).__name__}", DEFAULT_EVAL_CLOCK)

    m_acc, m_rej = ingest_metrics_rows(
        conn, read_csv_dicts(samples_dir / "dma_metrics.csv"), "dma_metrics.csv", valid_dmas
    )
    r_acc, r_rej = ingest_citizen_reports_rows(
        conn, read_csv_dicts(samples_dir / "citizen_reports.csv"), "citizen_reports.csv", dmas, gazetteer
    )
    inv_acc, inv_rej = ingest_metrics_rows(
        conn, read_csv_dicts(samples_dir / "invalid_ingest.csv"), "invalid_ingest.csv", valid_dmas
    )

    baseline_summary = extend_28_day_baseline(conn)
    seed_initial_cases(conn)

    set_runtime_value(conn, "active_scenario", "baseline")
    set_runtime_value(conn, "eval_clock", DEFAULT_EVAL_CLOCK)
    set_runtime_value(conn, "global_ingest_status", "ok")
    set_runtime_value(conn, "faults", {"citizen_nlp_down": False, "model_down": False})

    return {
        "dmas": len(dmas),
        "metrics_accepted": m_acc,
        "reports_accepted": r_acc,
        "invalid_rejected": m_rej + r_rej + inv_rej,
        "invalid_ingest_accepted": inv_acc,
        "baseline_summary": baseline_summary,
    }
