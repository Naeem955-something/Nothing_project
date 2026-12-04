# Responsible Design & Safety Notes (`RESPONSIBLE_DESIGN.md`)

## 1. Human-in-the-Loop Command Architecture
- This platform is strictly an **advisory decision-support tool** — never an autonomous physical control or billing enforcement system.
- Every actionable item uses explicit human ownership (`owner`), tracked case state transitions (`OPEN -> ASSIGNED -> ACKNOWLEDGED -> IN_PROGRESS -> RESOLVED/ESCALATED -> CLOSED`), and an append-only audit trail. Illegal manual transitions (e.g., `OPEN -> CLOSED`) return HTTP `400`.

## 2. Guardrails Against Theft Verdicts & Punitive Automation
- `work_orders.csv` includes type `illegal_connection_review`. In full compliance with competition guardrails, it is presented strictly as a **review category**, never as proof or a verdict of illegal use, theft, or fraud.
- All English and Bangla notes use safe language: *"suspected loss"*, *"unusual pattern"*, *"needs verification"*, *"verification-first"*, *"possible billing-batch artifact"*, and *"review required"*.

## 3. Uncertainty, Conflict & Stale-Data Caps
- Hard policy ceilings (`app/config.py` & `app/fusion.py`):
  - `STALE <= 0.60`, `OFFLINE <= 0.45`, `ROLE_DOWN <= 0.60`, `LIMITED_BASELINE <= 0.65`, `UNRESOLVED_CONFLICT <= 0.50`, `GLOBAL_INGEST_DEGRADED <= 0.65`.
- `HIGH` confidence is never shown when telemetry is stale/offline, a role is unavailable, baseline is limited, or citizen-vs-SCADA conflict is active.
- Automatic crew dispatch is blocked whenever `review_required = true`, telemetry is degraded, or a billing artifact is detected.

## 4. Resilience & Evidence-Bound Explanations
- Toggling `citizen_nlp_down` degrades gracefully with remaining roles continuing and `review_required = true`.
- Toggling `model_down` activates the deterministic `fallback_deterministic` ranker and forces `review_required = true`.
- Explanations in English and Bengali are generated from deterministic templates bound directly to stored metrics, timestamps, and work-order IDs (zero ungrounded LLM text).
- Structured logs redact raw complaint text and personal identifiers.
