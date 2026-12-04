"""Dedicated Fusion Policy Layer + Safety Caps (Master Plan Sections 26-28)."""

from typing import Any, Dict, List

from app.config import (
    CAP_CONFLICT,
    CAP_GLOBAL_DEGRADED,
    CAP_LIMITED_BASELINE,
    CAP_OFFLINE,
    CAP_ROLE_DOWN,
    CAP_STALE,
    CONFIDENCE_HIGH_MIN,
)


def fuse_dma_signals(
    dma_id: str,
    temporal: Dict[str, Any],
    hydraulic: Dict[str, Any],
    citizen: Dict[str, Any],
    critical_sites: List[Dict[str, Any]],
    model_down: bool = False,
    global_ingest_status: str = "ok",
) -> Dict[str, Any]:
    """
    Combine independent role outputs through an explicit policy state machine
    with named confidence factors and hard safety thresholds.
    """
    t_score = float(temporal.get("temporal_score", 0.0))
    h_score = float(hydraulic.get("hydraulic_score", 0.0))
    c_score = float(citizen.get("citizen_score", 0.0))
    citizen_down = citizen.get("status") == "unavailable"

    pattern = temporal.get("pattern", "nominal")
    sensor_status = hydraulic.get("sensor_status", "live")
    baseline_quality = temporal.get("baseline_quality", "limited")
    data_age_min = int(hydraulic.get("data_age_minutes", 0))

    conflicts: List[str] = []
    caps_applied: List[str] = []

    if pattern == "billing_batch_artifact":
        fusion_state = "billing_artifact"
        artifact_flag = True
        verification_first = True
        review_required = False
    elif sensor_status == "offline":
        fusion_state = "offline_sensor"
        artifact_flag = False
        verification_first = True
        review_required = True
    elif sensor_status == "stale":
        fusion_state = "stale_sensor"
        artifact_flag = False
        verification_first = True
        review_required = True
    elif (c_score >= 0.40 or citizen.get("burst_detected")) and t_score < 0.25 and h_score < 0.30:
        fusion_state = "citizen_vs_scada"
        artifact_flag = False
        verification_first = True
        review_required = True
        conflicts.append(
            "Citizen reports spiked while SCADA night flow and apparent loss stayed flat (verification-first)"
        )
    elif citizen_down or model_down:
        fusion_state = "role_down"
        artifact_flag = False
        verification_first = True
        review_required = True
    elif t_score >= 0.50 and (h_score >= 0.35 or c_score >= 0.35):
        fusion_state = "multi_signal_agreement"
        artifact_flag = False
        verification_first = False
        review_required = baseline_quality == "limited"
    elif t_score >= 0.45:
        fusion_state = "temporal_signal_only"
        artifact_flag = False
        verification_first = True
        review_required = baseline_quality == "limited"
    else:
        fusion_state = "nominal"
        artifact_flag = False
        verification_first = False
        review_required = False

    if citizen.get("needs_geo_review_count", 0) > 0:
        conflicts.append("Some linked reports have ambiguous location cues requiring operator verification")
        review_required = True

    if fusion_state == "multi_signal_agreement":
        signal_agreement = 0.28
    elif fusion_state in ("temporal_signal_only", "nominal"):
        signal_agreement = 0.20
    elif fusion_state == "billing_artifact":
        signal_agreement = 0.22
    else:
        signal_agreement = 0.12

    if sensor_status == "live":
        freshness = 0.22
    elif sensor_status == "stale":
        freshness = 0.08
    else:
        freshness = 0.02

    active_roles = (1 if t_score >= 0 else 0) + (1 if h_score >= 0 else 0) + (0 if citizen_down else 1)
    evidence_completeness = round(0.07 * active_roles, 3)

    if baseline_quality == "high":
        bq_factor = 0.18
    elif baseline_quality == "medium":
        bq_factor = 0.14
    else:
        bq_factor = 0.07

    criticality_support = 0.06 if critical_sites else 0.02
    conflict_penalty = -0.18 if conflicts else 0.0
    missing_role_penalty = -0.15 if (citizen_down or model_down) else 0.0

    raw_conf = (
        signal_agreement
        + freshness
        + evidence_completeness
        + bq_factor
        + criticality_support
        + conflict_penalty
        + missing_role_penalty
    )
    confidence = max(0.10, min(0.95, raw_conf))

    if sensor_status == "offline":
        confidence = min(confidence, CAP_OFFLINE)
        caps_applied.append(f"OFFLINE <= {CAP_OFFLINE:.2f}")
        review_required = True
    elif sensor_status == "stale":
        confidence = min(confidence, CAP_STALE)
        caps_applied.append(f"STALE <= {CAP_STALE:.2f}")
        review_required = True

    if citizen_down or model_down:
        confidence = min(confidence, CAP_ROLE_DOWN)
        caps_applied.append(f"ROLE_DOWN <= {CAP_ROLE_DOWN:.2f}")
        review_required = True

    if baseline_quality == "limited":
        confidence = min(confidence, CAP_LIMITED_BASELINE)
        caps_applied.append(f"LIMITED_BASELINE <= {CAP_LIMITED_BASELINE:.2f}")

    if fusion_state == "citizen_vs_scada":
        confidence = min(confidence, CAP_CONFLICT)
        caps_applied.append(f"UNRESOLVED_CONFLICT <= {CAP_CONFLICT:.2f}")
        review_required = True

    if global_ingest_status != "ok":
        confidence = min(confidence, CAP_GLOBAL_DEGRADED)
        caps_applied.append(f"GLOBAL_INGEST_DEGRADED <= {CAP_GLOBAL_DEGRADED:.2f}")

    confidence = round(confidence, 2)

    if (
        confidence >= CONFIDENCE_HIGH_MIN
        and sensor_status == "live"
        and global_ingest_status == "ok"
        and not citizen_down
        and not model_down
        and baseline_quality != "limited"
        and fusion_state != "citizen_vs_scada"
    ):
        confidence_label = "HIGH"
    elif confidence >= 0.45:
        confidence_label = "MEDIUM"
    else:
        confidence_label = "LOW"

    auto_dispatch_blocked = (
        sensor_status in ("stale", "offline")
        or review_required
        or fusion_state in ("citizen_vs_scada", "billing_artifact", "role_down")
    )

    return {
        "state": fusion_state,
        "confidence": confidence,
        "confidence_label": confidence_label,
        "review_required": bool(review_required),
        "verification_first": bool(verification_first),
        "artifact_flag": bool(artifact_flag),
        "auto_dispatch_blocked": bool(auto_dispatch_blocked),
        "conflicts": conflicts,
        "caps_applied": caps_applied,
        "data_age_minutes": data_age_min,
        "missing_roles": [
            r for r, flag in (("citizen_nlp", citizen_down), ("t4_model", model_down)) if flag
        ],
        "confidence_factors": {
            "signal_agreement": round(signal_agreement, 3),
            "freshness": round(freshness, 3),
            "evidence_completeness": round(evidence_completeness, 3),
            "baseline_quality": round(bq_factor, 3),
            "criticality_support": round(criticality_support, 3),
            "conflict_penalty": round(conflict_penalty, 3),
            "missing_role_penalty": round(missing_role_penalty, 3),
        },
    }
