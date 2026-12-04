"""Intelligence Role 2: Hydraulic & Telemetry Analysis (Master Plan Section 18)."""

from typing import Any, Dict, List

from app.ingest import parse_utc_ts


SEVERITY_WEIGHT = {"high": 1.0, "medium": 0.6, "low": 0.3}


def run_hydraulic_role(
    dmas: List[Dict[str, Any]],
    pressure_events_by_dma: Dict[str, List[Dict[str, Any]]],
    sensor_status_by_dma: Dict[str, Dict[str, Any]],
    work_orders_by_dma: Dict[str, List[Dict[str, Any]]],
    temporal_by_dma: Dict[str, Dict[str, Any]],
    eval_clock: str,
) -> Dict[str, Dict[str, Any]]:
    """
    Focused strictly on hydraulic/telemetry evidence:
    - pressure events & severity
    - sensor freshness & live/stale/offline status
    - pressure-vs-demand relationship
    - work-order age
    (SLA remaining, critical sites, and crew feasibility belong strictly in Ranker.)
    """
    results: Dict[str, Dict[str, Any]] = {}
    eval_dt = parse_utc_ts(eval_clock)

    for dma in dmas:
        dma_id = dma["dma_id"]
        pe_list = pressure_events_by_dma.get(dma_id, [])
        sens = sensor_status_by_dma.get(dma_id, {})
        wo_list = work_orders_by_dma.get(dma_id, [])
        temp = temporal_by_dma.get(dma_id, {})

        feed_status = sens.get("feed_status", "live")
        last_live_at = sens.get("last_live_at", eval_clock)
        overlay_ts = sens.get("overlay_timestamp")

        try:
            last_live_dt = parse_utc_ts(last_live_at)
            data_age_minutes = max(0, int(round((eval_dt - last_live_dt).total_seconds() / 60.0)))
        except Exception:
            data_age_minutes = 0

        metric_flags = temp.get("latest_flags", ["ok"])
        if feed_status == "live" and "stale" in metric_flags:
            feed_status = "stale"

        pressure_score = 0.0
        highest_sev = "nominal"
        min_kpa = 160.0
        open_pe_count = 0
        evidence: List[str] = []

        if pe_list:
            max_sev_w = 0.0
            for pe in pe_list:
                w = SEVERITY_WEIGHT.get(pe["severity"], 0.3)
                is_open = pe.get("ts_end") is None
                if is_open:
                    open_pe_count += 1
                    w = min(1.0, w + 0.15)
                if w > max_sev_w:
                    max_sev_w = w
                    highest_sev = pe["severity"]
                min_kpa = min(min_kpa, float(pe["pressure_kpa"]))
            pressure_score = max_sev_w
            evidence.append(
                f"Pressure event severity={highest_sev} (min {min_kpa:.0f} kPa, {open_pe_count} open event)"
            )
        else:
            evidence.append("No active pressure drop events recorded (nominal telemetry)")

        inflow_kl = float(temp.get("latest_inflow_kl", 400.0))
        hourly_inflow = max(inflow_kl / 24.0, 1.0)
        pressure_demand_ratio = round((min_kpa / 155.0) / max(0.75, min(1.5, hourly_inflow / 20.0)), 2)

        max_wo_age_hours = 0.0
        open_wo_ids: List[str] = []
        for wo in wo_list:
            if wo["status"] != "closed":
                opened_dt = parse_utc_ts(wo["opened_at"])
                age_h = max(0.0, (eval_dt - opened_dt).total_seconds() / 3600.0)
                max_wo_age_hours = max(max_wo_age_hours, age_h)
                open_wo_ids.append(wo["wo_id"])

        wo_age_score = 0.0
        if open_wo_ids:
            wo_age_score = min(0.35, (max_wo_age_hours / 336.0) * 0.35)
            evidence.append(
                f"Open work order(s) {', '.join(open_wo_ids)} open for {int(round(max_wo_age_hours))}h (~{max_wo_age_hours / 24.0:.1f}d)"
            )
        else:
            evidence.append("No open hydraulic work orders")

        if feed_status != "live":
            evidence.append(
                f"Telemetry feed is {feed_status} (last live {last_live_at}, data age {data_age_minutes} min)"
            )

        hydraulic_score = round(min(1.0, 0.70 * pressure_score + wo_age_score), 3)

        results[dma_id] = {
            "hydraulic_score": hydraulic_score,
            "pressure_status": highest_sev,
            "min_pressure_kpa": round(min_kpa, 1),
            "open_pressure_events": open_pe_count,
            "sensor_status": feed_status,
            "sensor_id": sens.get("sensor_id", f"SNS-{dma_id.replace('DMA-', '')}"),
            "last_live_at": last_live_at,
            "overlay_timestamp": overlay_ts,
            "data_age_minutes": data_age_minutes,
            "work_order_age_hours": round(max_wo_age_hours, 1),
            "open_work_orders": open_wo_ids,
            "pressure_demand_ratio": pressure_demand_ratio,
            "evidence": evidence,
        }

    return results
