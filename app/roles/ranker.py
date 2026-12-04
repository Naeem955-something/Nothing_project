"""Impact / Operational Ranker + Deterministic Fallback Ranker (Master Plan Sections 19-21, 29-31)."""

from typing import Any, Dict, List

from app.ingest import parse_utc_ts


def _compute_sla_score(wo_list: List[Dict[str, Any]]) -> Dict[str, Any]:
    open_wos = [w for w in wo_list if w["status"] != "closed"]
    if not open_wos:
        return {"sla_points": 0, "min_sla_hours": None, "has_illegal_review_cat": False}

    min_sla = min(
        float(w["sla_hours_remaining"]) if w.get("sla_hours_remaining") is not None else 96.0
        for w in open_wos
    )
    if min_sla <= 24:
        pts = 12
    elif min_sla <= 48:
        pts = 10
    elif min_sla <= 72:
        pts = 7
    else:
        pts = 4

    has_illegal_cat = any(w.get("type") == "illegal_connection_review" for w in open_wos)
    return {"sla_points": pts, "min_sla_hours": min_sla, "has_illegal_review_cat": has_illegal_cat}


def _compute_criticality_score(sites: List[Dict[str, Any]]) -> Dict[str, Any]:
    if not sites:
        return {"criticality_points": 0, "site_names": [], "site_types": []}
    pts = 0
    for s in sites:
        if s["site_type"] == "hospital":
            pts += 8
        elif s["site_type"] == "clinic":
            pts += 7
        elif s["site_type"] == "school":
            pts += 5
        else:
            pts += 3
    return {
        "criticality_points": min(14, pts),
        "site_names": [s["name"] for s in sites],
        "site_types": [s["site_type"] for s in sites],
    }


def _recommend_action_and_crew(
    dma: Dict[str, Any],
    temporal: Dict[str, Any],
    fusion: Dict[str, Any],
    crews: List[Dict[str, Any]],
    crew_remaining_slots: Dict[str, int],
    eval_clock: str,
) -> Dict[str, Any]:
    pattern = temporal.get("pattern", "nominal")
    state = fusion.get("state", "nominal")
    eval_dt = parse_utc_ts(eval_clock)

    if state == "billing_artifact" or pattern == "billing_batch_artifact":
        desired_type = "meter_audit"
        action = "meter_billing_review"
    elif state in ("stale_sensor", "offline_sensor"):
        desired_type = "pressure_survey"
        action = "telemetry_check_and_human_review"
    elif state == "citizen_vs_scada":
        desired_type = "acoustic_survey"
        action = "verification_first_field_check"
    elif pattern in ("physical_leak_onset", "combined_heat_and_leak"):
        desired_type = "acoustic_survey"
        action = "acoustic_verification_before_excavation"
    elif pattern == "metrics_normalizing":
        desired_type = "acoustic_survey"
        action = "post_repair_monitoring"
    else:
        desired_type = "pressure_survey"
        action = "routine_monitoring"

    active_crews = []
    for c in crews:
        s_start = parse_utc_ts(c["shift_start"])
        s_end = parse_utc_ts(c["shift_end"])
        if c["status"] == "available" and s_start <= eval_dt <= s_end and crew_remaining_slots.get(c["crew_id"], 0) > 0:
            active_crews.append(c)

    chosen_crew = None
    for c in active_crews:
        if c["crew_type"] == desired_type:
            chosen_crew = c
            break
    if not chosen_crew and active_crews and desired_type != "meter_audit":
        chosen_crew = active_crews[0]

    if fusion.get("auto_dispatch_blocked"):
        return {
            "action": action,
            "crew": None,
            "crew_available": bool(chosen_crew),
            "crew_points": 4 if chosen_crew else 1,
            "dispatch_status": "blocked_pending_human_review",
            "next_feasible_shift": (
                "day_shift_02:00Z" if desired_type == "meter_audit" else (chosen_crew["crew_id"] if chosen_crew else "next_shift")
            ),
        }

    if chosen_crew and pattern in ("physical_leak_onset", "combined_heat_and_leak", "heat_demand_surge"):
        crew_remaining_slots[chosen_crew["crew_id"]] -= 1
        return {
            "action": action,
            "crew": chosen_crew["crew_id"],
            "crew_available": True,
            "crew_points": 10 if chosen_crew.get("base_zone_code") == dma["zone_code"] else 8,
            "dispatch_status": "ready_for_operator_assignment",
            "next_feasible_shift": "current_shift",
        }

    if pattern in ("physical_leak_onset", "combined_heat_and_leak") and not chosen_crew:
        return {
            "action": "queue_for_next_available_acoustic_crew",
            "crew": None,
            "crew_available": False,
            "crew_points": 2,
            "dispatch_status": "crew_unavailable_deferred",
            "next_feasible_shift": "day_shift_02:00Z",
        }

    return {
        "action": action,
        "crew": chosen_crew["crew_id"] if chosen_crew else None,
        "crew_available": bool(chosen_crew),
        "crew_points": 4,
        "dispatch_status": "advisory_only",
        "next_feasible_shift": "current_shift" if chosen_crew else "day_shift_02:00Z",
    }


def rank_all_dmas(
    dmas: List[Dict[str, Any]],
    temporal_by_dma: Dict[str, Dict[str, Any]],
    hydraulic_by_dma: Dict[str, Dict[str, Any]],
    citizen_output: Dict[str, Any],
    fusion_by_dma: Dict[str, Dict[str, Any]],
    critical_sites_by_dma: Dict[str, List[Dict[str, Any]]],
    work_orders_by_dma: Dict[str, List[Dict[str, Any]]],
    crews: List[Dict[str, Any]],
    eval_clock: str,
    model_down: bool = False,
) -> List[Dict[str, Any]]:
    """
    Compute priority scores & explicit factor contributions across all DMAs, apply
    crew capacity constraints in priority order, and support deterministic fallback.
    """
    per_dma_citizen = citizen_output.get("per_dma", {})
    preliminary: List[Dict[str, Any]] = []

    for dma in dmas:
        dma_id = dma["dma_id"]
        t = temporal_by_dma[dma_id]
        h = hydraulic_by_dma[dma_id]
        c = per_dma_citizen[dma_id]
        f = fusion_by_dma[dma_id]
        sites = critical_sites_by_dma.get(dma_id, [])
        wos = work_orders_by_dma.get(dma_id, [])

        sla_info = _compute_sla_score(wos)
        crit_info = _compute_criticality_score(sites)
        nrw_est = float(t.get("est_nrw_kl_day", 0.0))
        nrw_pts = 0 if f["artifact_flag"] else min(20, int(round(nrw_est / 10.0)))

        if model_down:
            t_pts = round(float(t["temporal_score"]) * 30)
            h_pts = round(float(h["hydraulic_score"]) * 22)
            c_pts = 0
            crit_pts = crit_info["criticality_points"]
            sla_pts = sla_info["sla_points"]
            ranker_mode = "fallback_deterministic"
        else:
            t_pts = round(float(t["temporal_score"]) * 28)
            h_pts = round(float(h["hydraulic_score"]) * 20)
            c_pts = round(float(c.get("citizen_score", 0.0)) * 12)
            crit_pts = crit_info["criticality_points"]
            sla_pts = sla_info["sla_points"]
            ranker_mode = "primary_multi_criteria"

        if f["artifact_flag"]:
            t_pts = min(t_pts, 4)
            raw_sum = t_pts + min(h_pts, 8) + min(sla_pts, 4)
        else:
            raw_sum = t_pts + h_pts + c_pts + crit_pts + sla_pts + nrw_pts
            if f["state"] == "citizen_vs_scada":
                raw_sum = min(raw_sum, 56)

        preliminary.append(
            {
                "dma": dma,
                "temporal": t,
                "hydraulic": h,
                "citizen": c,
                "fusion": f,
                "sla_info": sla_info,
                "crit_info": crit_info,
                "t_pts": t_pts,
                "h_pts": h_pts,
                "c_pts": c_pts,
                "crit_pts": crit_pts,
                "sla_pts": sla_pts,
                "nrw_pts": nrw_pts,
                "prelim_score": raw_sum,
                "ranker_mode": ranker_mode,
            }
        )

    preliminary.sort(key=lambda x: (x["prelim_score"], x["temporal"]["est_nrw_kl_day"]), reverse=True)
    crew_slots = {cr["crew_id"]: int(cr["max_jobs_per_shift"]) for cr in crews}

    ranked_items: List[Dict[str, Any]] = []
    for item in preliminary:
        dma = item["dma"]
        t = item["temporal"]
        h = item["hydraulic"]
        c = item["citizen"]
        f = item["fusion"]

        rec = _recommend_action_and_crew(
            dma=dma,
            temporal=t,
            fusion=f,
            crews=crews,
            crew_remaining_slots=crew_slots,
            eval_clock=eval_clock,
        )
        crew_pts = rec["crew_points"] if not f["artifact_flag"] else 2
        total_priority = max(1, min(100, int(item["prelim_score"] + crew_pts)))

        nrw_est = float(t.get("est_nrw_kl_day", 0.0))
        if nrw_est > 0:
            low_b = max(1, int(round(nrw_est * 0.85)))
            high_b = max(low_b + 2, int(round(nrw_est * 1.15)))
            nrw_band = f"{low_b}-{high_b} kL/day"
        else:
            nrw_band = "0-5 kL/day (nominal)"

        ranked_items.append(
            {
                "dma_id": dma["dma_id"],
                "dma_name": dma["name"],
                "zone_code": dma["zone_code"],
                "priority": total_priority,
                "pattern": t["pattern"],
                "roles": {
                    "temporal": t,
                    "hydraulic": h,
                    "citizen": c,
                    "impact": {
                        "nrw_band": nrw_band,
                        "est_nrw_kl_day": nrw_est,
                        "critical_sites": item["crit_info"]["site_names"],
                        "critical_site_types": item["crit_info"]["site_types"],
                        "min_sla_hours_remaining": item["sla_info"]["min_sla_hours"],
                        "has_illegal_review_category": item["sla_info"]["has_illegal_review_cat"],
                        "crew_available": rec["crew_available"],
                        "ranker_mode": item["ranker_mode"],
                    },
                },
                "fusion": f,
                "ranking_factors": {
                    "temporal": item["t_pts"],
                    "hydraulic": item["h_pts"],
                    "citizen": item["c_pts"],
                    "nrw_impact": item["nrw_pts"],
                    "criticality": item["crit_pts"],
                    "sla": item["sla_pts"],
                    "crew": crew_pts,
                },
                "recommendation": {
                    "action": rec["action"],
                    "crew": rec["crew"],
                    "dispatch_status": rec["dispatch_status"],
                    "next_feasible_shift": rec["next_feasible_shift"],
                },
                "data_quality": {
                    "pressure": h["sensor_status"],
                    "last_live_at": h["last_live_at"],
                    "overlay_timestamp": h["overlay_timestamp"],
                    "data_age_minutes": h["data_age_minutes"],
                    "baseline": t["baseline_quality"],
                    "observed_days": t["observed_days"],
                    "generated_days": t["generated_days"],
                },
            }
        )

    ranked_items.sort(key=lambda x: (x["priority"], x["fusion"]["confidence"]), reverse=True)
    for idx, entry in enumerate(ranked_items, start=1):
        entry["rank"] = idx

    return ranked_items
