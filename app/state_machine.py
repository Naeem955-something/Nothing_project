"""Strict Case Workflow State Machine & Audit Trail (Master Plan Sections 36-39)."""

import json
import sqlite3
from typing import Any, Dict, Optional

from app.config import DEFAULT_EVAL_CLOCK
from app.db import fetch_dicts


ALLOWED_MANUAL_TRANSITIONS = {
    "OPEN": {"ASSIGNED"},
    "ASSIGNED": {"ACKNOWLEDGED", "ESCALATED"},
    "ACKNOWLEDGED": {"IN_PROGRESS", "ESCALATED"},
    "IN_PROGRESS": {"RESOLVED", "ESCALATED"},
    "ESCALATED": {"IN_PROGRESS", "CLOSED"},
    "RESOLVED": {"CLOSED"},
    "CLOSED": set(),
}

EVENT_TO_TARGET_STATUS = {
    "assign": "ASSIGNED",
    "acknowledge": "ACKNOWLEDGED",
    "start_progress": "IN_PROGRESS",
    "resolve": "RESOLVED",
    "escalate": "ESCALATED",
    "close": "CLOSED",
}


class IllegalTransitionError(ValueError):
    """Raised when a manual state machine transition is invalid."""


def get_case_with_audit(conn: sqlite3.Connection, case_id: str) -> Optional[Dict[str, Any]]:
    row = conn.execute("SELECT * FROM cases WHERE case_id = ?", (case_id,)).fetchone()
    if not row:
        return None
    case_dict = dict(row)
    audit = fetch_dicts(
        conn,
        "SELECT id, case_id, event, actor, timestamp, metadata FROM audit_log WHERE case_id = ? ORDER BY id ASC",
        (case_id,),
    )
    for entry in audit:
        try:
            entry["metadata"] = json.loads(entry["metadata"]) if entry["metadata"] else {}
        except Exception:
            pass
    case_dict["audit_log"] = audit
    return case_dict


def transition_case(
    conn: sqlite3.Connection,
    case_id: str,
    target_status: Optional[str] = None,
    event: Optional[str] = None,
    actor: str = "operator",
    owner: Optional[str] = None,
    next_action: Optional[str] = None,
    resolution_code: Optional[str] = None,
    notes: Optional[str] = None,
    closed_at: Optional[str] = None,
    timestamp: str = DEFAULT_EVAL_CLOCK,
) -> Dict[str, Any]:
    row = conn.execute("SELECT * FROM cases WHERE case_id = ?", (case_id,)).fetchone()
    if not row:
        raise KeyError(f"Case not found: {case_id}")

    current = dict(row)
    cur_status = current["status"]

    if event == "wo_closed" and actor == "system":
        if cur_status == "CLOSED":
            raise IllegalTransitionError("Case is already CLOSED")
        new_status = "CLOSED"
        preserved_owner = current.get("owner")
        resolved_time = closed_at or timestamp
        conn.execute(
            """
            UPDATE cases
            SET status = ?, owner = ?, updated_at = ?, resolution_code = ?, closed_at = ?,
                notes = ?, next_action = 'case_closed_monitoring'
            WHERE case_id = ?
            """,
            (
                new_status,
                preserved_owner,
                resolved_time,
                resolution_code or current.get("resolution_code"),
                resolved_time,
                notes or current.get("notes"),
                case_id,
            ),
        )
        conn.execute(
            "INSERT INTO audit_log (case_id, event, actor, timestamp, metadata) VALUES (?, 'WO_CLOSED', 'system', ?, ?)",
            (
                case_id,
                resolved_time,
                json.dumps(
                    {
                        "from_status": cur_status,
                        "to_status": new_status,
                        "preserved_owner": preserved_owner,
                        "resolution_code": resolution_code,
                        "notes": notes,
                    }
                ),
            ),
        )
        return get_case_with_audit(conn, case_id)

    if not target_status and event:
        target_status = EVENT_TO_TARGET_STATUS.get(event.lower())
    if not target_status:
        raise IllegalTransitionError("Must supply a valid target_status or event")

    target_status = target_status.upper()
    allowed = ALLOWED_MANUAL_TRANSITIONS.get(cur_status, set())
    if target_status not in allowed:
        raise IllegalTransitionError(
            f"Illegal transition from {cur_status} to {target_status}. Allowed: {sorted(allowed)}"
        )

    new_owner = owner if owner is not None else current.get("owner")
    if target_status == "ASSIGNED" and not new_owner:
        new_owner = "crew_lead_night"

    new_action = next_action if next_action is not None else current.get("next_action")
    new_res_code = resolution_code if resolution_code is not None else current.get("resolution_code")
    new_notes = notes if notes is not None else current.get("notes")
    new_closed_at = (closed_at or timestamp) if target_status in ("RESOLVED", "CLOSED") else current.get("closed_at")

    conn.execute(
        """
        UPDATE cases
        SET status = ?, owner = ?, next_action = ?, updated_at = ?,
            resolution_code = ?, closed_at = ?, notes = ?
        WHERE case_id = ?
        """,
        (target_status, new_owner, new_action, timestamp, new_res_code, new_closed_at, new_notes, case_id),
    )
    event_name = (event or target_status).upper()
    conn.execute(
        "INSERT INTO audit_log (case_id, event, actor, timestamp, metadata) VALUES (?, ?, ?, ?, ?)",
        (
            case_id,
            event_name,
            actor,
            timestamp,
            json.dumps(
                {
                    "from_status": cur_status,
                    "to_status": target_status,
                    "owner": new_owner,
                    "resolution_code": new_res_code,
                    "notes": new_notes,
                }
            ),
        ),
    )

    if current.get("wo_id"):
        wo_status = {
            "ASSIGNED": "assigned",
            "ACKNOWLEDGED": "in_progress",
            "IN_PROGRESS": "in_progress",
            "ESCALATED": "escalated",
            "RESOLVED": "closed",
            "CLOSED": "closed",
        }.get(target_status, "open")
        conn.execute(
            "UPDATE work_orders SET status = ?, closed_at = COALESCE(?, closed_at), resolution_code = COALESCE(?, resolution_code) WHERE wo_id = ?",
            (wo_status, new_closed_at, new_res_code, current["wo_id"]),
        )

    return get_case_with_audit(conn, case_id)
