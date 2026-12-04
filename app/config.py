"""Centralized configuration and frozen safety policy thresholds (Master Plan Section 28)."""

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = Path(os.getenv("DATA_DIR", BASE_DIR / "data"))
SAMPLES_DIR = DATA_DIR / "samples"
SCENARIOS_DIR = DATA_DIR / "scenarios"
SCHEMAS_DIR = DATA_DIR / "schemas"
ARTIFACTS_DIR = Path(os.getenv("ARTIFACTS_DIR", BASE_DIR / "artifacts"))
DB_PATH = Path(os.getenv("DB_PATH", BASE_DIR / "neurahack.db"))

ENABLE_MINILM = os.getenv("ENABLE_MINILM", "false").lower() in ("1", "true", "yes")
DEFAULT_EVAL_CLOCK = "2025-12-01T18:00:00Z"

# Frozen Safety & Confidence Policy Thresholds
CONFIDENCE_HIGH_MIN = 0.75
CAP_STALE = 0.60
CAP_OFFLINE = 0.45
CAP_ROLE_DOWN = 0.60
CAP_LIMITED_BASELINE = 0.65
CAP_CONFLICT = 0.50
CAP_GLOBAL_DEGRADED = 0.65

ALLOWED_QUALITY_FLAGS = {"ok", "estimated", "stale", "interpolated", "billing_batch"}
ALLOWED_CHANNELS = {"app", "call_center", "social", "ward_booth"}
ALLOWED_LANGUAGES = {"bn", "en", "mixed"}
ALLOWED_WO_TYPES = {
    "suspected_leak",
    "meter_audit",
    "pressure_survey",
    "illegal_connection_review",
}
ALLOWED_WO_STATUSES = {"open", "assigned", "in_progress", "closed", "escalated"}
ALLOWED_SEVERITIES = {"low", "medium", "high"}
ALLOWED_FEED_STATUSES = {"live", "stale", "offline"}
