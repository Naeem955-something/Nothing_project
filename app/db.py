"""SQLite database persistence layer (Master Plan Section 7)."""

import json
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional

from app.config import DB_PATH


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS dmas (
    dma_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    zone_code TEXT NOT NULL,
    centroid_lat REAL NOT NULL,
    centroid_lon REAL NOT NULL,
    population_est INTEGER DEFAULT 0,
    pipe_km_est REAL DEFAULT 0.0,
    parent_dma_id TEXT,
    polygon_json TEXT
);

CREATE TABLE IF NOT EXISTS dma_metrics (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    dma_id TEXT NOT NULL,
    ts TEXT NOT NULL,
    metered_consumption_kl REAL NOT NULL,
    night_flow_kl_h REAL NOT NULL,
    inflow_kl REAL NOT NULL,
    data_quality_flags TEXT NOT NULL,
    is_generated INTEGER NOT NULL DEFAULT 0,
    observed_days INTEGER NOT NULL DEFAULT 0,
    generated_days INTEGER NOT NULL DEFAULT 0,
    baseline_quality TEXT NOT NULL DEFAULT 'limited',
    scenario_id TEXT DEFAULT 'baseline',
    overlay_timestamp TEXT,
    source TEXT DEFAULT 'samples'
);

CREATE TABLE IF NOT EXISTS offline_ground_truth (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    dma_id TEXT NOT NULL,
    ts TEXT NOT NULL,
    ground_truth_tag TEXT,
    source TEXT DEFAULT 'samples'
);

CREATE TABLE IF NOT EXISTS citizen_reports (
    report_id TEXT PRIMARY KEY,
    ts TEXT NOT NULL,
    channel TEXT NOT NULL,
    text TEXT NOT NULL,
    language TEXT NOT NULL,
    landmark TEXT,
    dma_id_hint TEXT,
    lat REAL,
    lon REAL,
    duplicate_of TEXT,
    resolved_dma_id TEXT,
    needs_geo_review INTEGER NOT NULL DEFAULT 0,
    resolution_method TEXT,
    scenario_id TEXT DEFAULT 'baseline',
    overlay_timestamp TEXT,
    source TEXT DEFAULT 'samples'
);

CREATE TABLE IF NOT EXISTS pressure_events (
    event_id TEXT PRIMARY KEY,
    dma_id TEXT NOT NULL,
    ts_start TEXT NOT NULL,
    ts_end TEXT,
    severity TEXT NOT NULL,
    pressure_kpa REAL NOT NULL,
    sensor_id TEXT,
    feed_status TEXT DEFAULT 'live'
);

CREATE TABLE IF NOT EXISTS sensor_status (
    dma_id TEXT PRIMARY KEY,
    sensor_id TEXT,
    feed_status TEXT NOT NULL DEFAULT 'live',
    last_live_at TEXT,
    overlay_timestamp TEXT,
    scenario_id TEXT DEFAULT 'baseline'
);

CREATE TABLE IF NOT EXISTS work_orders (
    wo_id TEXT PRIMARY KEY,
    dma_id TEXT NOT NULL,
    opened_at TEXT NOT NULL,
    type TEXT NOT NULL,
    status TEXT NOT NULL,
    priority_hint TEXT,
    sla_hours_remaining REAL,
    assignee_role TEXT,
    closed_at TEXT,
    resolution_code TEXT,
    notes TEXT
);

CREATE TABLE IF NOT EXISTS critical_sites (
    site_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    site_type TEXT NOT NULL,
    dma_id TEXT NOT NULL,
    lat REAL NOT NULL,
    lon REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS crews (
    crew_id TEXT PRIMARY KEY,
    crew_name TEXT NOT NULL,
    crew_type TEXT NOT NULL,
    assignee_role TEXT,
    shift TEXT NOT NULL,
    shift_start TEXT NOT NULL,
    shift_end TEXT NOT NULL,
    status TEXT NOT NULL,
    base_zone_code TEXT,
    max_jobs_per_shift INTEGER NOT NULL DEFAULT 1
);

CREATE TABLE IF NOT EXISTS landmark_gazetteer (
    landmark_id TEXT PRIMARY KEY,
    landmark TEXT NOT NULL,
    aliases TEXT NOT NULL,
    dma_id TEXT NOT NULL,
    lat REAL NOT NULL,
    lon REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS cases (
    case_id TEXT PRIMARY KEY,
    dma_id TEXT NOT NULL,
    wo_id TEXT,
    status TEXT NOT NULL,
    owner TEXT,
    next_action TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    resolution_code TEXT,
    closed_at TEXT,
    notes TEXT
);

CREATE TABLE IF NOT EXISTS audit_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    case_id TEXT NOT NULL,
    event TEXT NOT NULL,
    actor TEXT NOT NULL,
    timestamp TEXT NOT NULL,
    metadata TEXT
);

CREATE TABLE IF NOT EXISTS rejected_rows (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    source TEXT NOT NULL,
    row_number INTEGER NOT NULL,
    row_data TEXT NOT NULL,
    reason_code TEXT NOT NULL,
    timestamp TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS decisions_cache (
    dma_id TEXT PRIMARY KEY,
    priority INTEGER NOT NULL,
    decision_json TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS runtime_state (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
"""


def get_connection(db_path: Optional[Path] = None) -> sqlite3.Connection:
    path = Path(db_path or DB_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA synchronous=NORMAL;")
    return conn


@contextmanager
def db_session(db_path: Optional[Path] = None):
    conn = get_connection(db_path)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path: Optional[Path] = None) -> None:
    with db_session(db_path) as conn:
        conn.executescript(SCHEMA_SQL)


def clear_all_tables(conn: sqlite3.Connection) -> None:
    tables = [
        "dmas",
        "dma_metrics",
        "offline_ground_truth",
        "citizen_reports",
        "pressure_events",
        "sensor_status",
        "work_orders",
        "critical_sites",
        "crews",
        "landmark_gazetteer",
        "cases",
        "audit_log",
        "rejected_rows",
        "decisions_cache",
        "runtime_state",
    ]
    for tbl in tables:
        conn.execute(f"DELETE FROM {tbl}")


def get_runtime_value(conn: sqlite3.Connection, key: str, default: Any = None) -> Any:
    row = conn.execute("SELECT value FROM runtime_state WHERE key = ?", (key,)).fetchone()
    if row is None:
        return default
    try:
        return json.loads(row["value"])
    except json.JSONDecodeError:
        return row["value"]


def set_runtime_value(conn: sqlite3.Connection, key: str, value: Any) -> None:
    conn.execute(
        "INSERT OR REPLACE INTO runtime_state (key, value) VALUES (?, ?)",
        (key, json.dumps(value)),
    )


def fetch_dicts(conn: sqlite3.Connection, query: str, params: tuple = ()) -> List[Dict[str, Any]]:
    rows = conn.execute(query, params).fetchall()
    return [dict(r) for r in rows]
