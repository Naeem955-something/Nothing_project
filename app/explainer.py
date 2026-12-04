"""Evidence-Bound Deterministic Bilingual Explainer (Master Plan Sections 50 & 55)."""

from typing import Any, Dict, List


SAFE_PATTERN_LABELS_EN = {
    "physical_leak_onset": "Suspected physical water loss pattern",
    "combined_heat_and_leak": "Combined demand surge and suspected physical loss",
    "heat_demand_surge": "Demand surge pattern (unlikely physical leak alone)",
    "billing_batch_artifact": "Possible billing-batch artifact (not a physical leak)",
    "metrics_normalizing": "Metrics normalizing following work-order activity",
    "nominal": "Nominal baseline behavior",
}

SAFE_PATTERN_LABELS_BN = {
    "physical_leak_onset": "সম্ভাব্য ভৌত পানি অপচয় / লিক প্যাটার্ন",
    "combined_heat_and_leak": "চাহিদা বৃদ্ধি ও সম্ভাব্য ভৌত ক্ষয়ের সম্মিলিত প্যাটার্ন",
    "heat_demand_surge": "গরম/চাহিদাজনিত ব্যবহার বৃদ্ধি (একক লিক নয়)",
    "billing_batch_artifact": "সম্ভাব্য বিলিং-ব্যাচ ডেটা প্রভাব (ভৌত লিক নয়)",
    "metrics_normalizing": "মেরামতের পর প্রবাহ স্বাভাবিক অবস্থায় ফিরছে",
    "nominal": "স্বাভাবিক বেসলাইন অবস্থা",
}

SAFE_ACTION_LABELS_BN = {
    "acoustic_verification_before_excavation": "খননের আগে শব্দ শনাক্তকারী দল দিয়ে যাচাই করা",
    "verification_first_field_check": "প্রথমে মাঠ পর্যায়ে যাচাই করা (অনিশ্চিত অভিযোগ)",
    "telemetry_check_and_human_review": "সেন্সর ফিড যাচাই ও মানবিক পর্যালোচনা (স্বয়ংক্রিয় ডিসপ্যাচ বন্ধ)",
    "meter_billing_review": "মিটার ও বিলিং ব্যাচ নিরীক্ষা করা",
    "post_repair_monitoring": "পরবর্তী পর্যবেক্ষণ অব্যাহত রাখা",
    "queue_for_next_available_acoustic_crew": "পরবর্তী উপলব্ধ অ্যাকোস্টিক দলের জন্য তালিকায় রাখা",
    "routine_monitoring": "নিয়মিত পর্যবেক্ষণ",
}


def build_explanation(decision: Dict[str, Any]) -> Dict[str, Any]:
    """
    Generate deterministic English + Bangla explanation strictly bound to stored
    decision metrics, timestamps, work orders, and safety policies.
    """
    dma_id = decision["dma_id"]
    rank = decision.get("rank", "-")
    pattern = decision["pattern"]
    t = decision["roles"]["temporal"]
    h = decision["roles"]["hydraulic"]
    c = decision["roles"]["citizen"]
    imp = decision["roles"]["impact"]
    f = decision["fusion"]
    rec = decision["recommendation"]
    dq = decision["data_quality"]

    en_lines: List[str] = []
    en_lines.append(
        f"{dma_id} ({decision['dma_name']}) is ranked #{rank} (priority {decision['priority']}/100) — {SAFE_PATTERN_LABELS_EN.get(pattern, pattern)}."
    )

    if pattern == "billing_batch_artifact":
        en_lines.append(
            f"Apparent loss is {t['apparent_loss_kl']} kL (negative artifact signature) with night flow at {t['latest_night_flow_kl_h']} kL/h ({t['night_flow_uplift_pct']:+.1f}% vs 28d baseline)."
        )
    else:
        en_lines.append(
            f"Night flow is {t['latest_night_flow_kl_h']} kL/h ({t['night_flow_uplift_pct']:+.1f}% vs 28d baseline {t['baseline_night_flow_kl_h']} kL/h; MAD z={t['night_flow_z']}); apparent loss is {t['apparent_loss_kl']} kL."
        )

    open_wos = h.get("open_work_orders", [])
    wo_text = (
        f"open work order(s) {', '.join(open_wos)} ({int(round(h['work_order_age_hours']))}h old)"
        if open_wos
        else "no open work orders"
    )
    if h["sensor_status"] == "live":
        en_lines.append(f"Pressure telemetry is live ({h['pressure_status']} event status, min {h['min_pressure_kpa']} kPa); {wo_text}.")
    else:
        en_lines.append(
            f"WARNING: Pressure sensor {h['sensor_id']} is {h['sensor_status'].upper()} (last live {dq['last_live_at']}, data age {dq['data_age_minutes']} min); last known readings retained with {wo_text}."
        )

    if c.get("status") == "unavailable":
        en_lines.append("Citizen NLP role is currently unavailable; ranking falls back to remaining telemetry and operational signals.")
    elif c.get("raw_report_count", 0) > 0:
        en_lines.append(
            f"Citizen channel received {c['raw_report_count']} report(s) clustered into {c['unique_cluster_count']} unique incident(s) ({c['duplicate_count']} duplicates collapsed)."
        )

    if imp.get("critical_sites"):
        en_lines.append(f"Critical sites in DMA: {', '.join(imp['critical_sites'])} (estimated NRW band: {imp['nrw_band']}).")
    if imp.get("has_illegal_review_category"):
        en_lines.append("Note: Linked work order includes review category 'illegal_connection_review' (review category only — never proof of illegal use).")

    if f["conflicts"]:
        en_lines.append("Signal disagreement: " + "; ".join(f["conflicts"]) + ".")
    if dq["baseline"] == "limited":
        en_lines.append(f"Baseline caveat: only {dq['observed_days']} observed day(s) + {dq['generated_days']} synthetic days (limited baseline).")

    en_lines.append(
        f"Recommended next step: {rec['action'].replace('_', ' ')} (crew: {rec['crew'] or 'none auto-dispatched'}). Decision confidence: {f['confidence_label']} ({int(round(f['confidence'] * 100))}%)."
    )
    human_decision = (
        "Human review required before any field dispatch; verify conflicting or stale signals first."
        if f["review_required"]
        else "Operator to confirm crew assignment, safety clearance, and field verification scope."
    )

    bn_pat = SAFE_PATTERN_LABELS_BN.get(pattern, pattern)
    bn_act = SAFE_ACTION_LABELS_BN.get(rec["action"], rec["action"])
    bn_conf = {"HIGH": "উচ্চ", "MEDIUM": "মাঝারি", "LOW": "কম"}.get(f["confidence_label"], f["confidence_label"])

    bn_parts = [
        f"{dma_id} এলাকায় ({decision['dma_name']}) র‍্যাঙ্ক #{rank} — {bn_pat}।",
        f"রাতের প্রবাহ {t['latest_night_flow_kl_h']} kL/h (২৮ দিনের বেসলাইনের তুলনায় {t['night_flow_uplift_pct']:+.1f}%) এবং আপাত ক্ষতি {t['apparent_loss_kl']} kL।",
    ]
    if c.get("status") != "unavailable" and c.get("raw_report_count", 0) > 0:
        bn_parts.append(
            f"নাগরিক অভিযোগ {c['raw_report_count']}টি (ডুপ্লিকেট বাদে {c['unique_cluster_count']}টি মূল ক্লাস্টার) পাওয়া গেছে।"
        )
    if h["sensor_status"] != "live":
        bn_parts.append(
            f"সতর্কতা: চাপ সেন্সর {dq['data_age_minutes']} মিনিট ধরে {h['sensor_status']} থাকায় আস্থা কমানো হয়েছে এবং মানবিক যাচাই বাধ্যতামূলক।"
        )
    elif f["conflicts"]:
        bn_parts.append("সিগন্যালগুলোর মধ্যে অসামঞ্জস্য রয়েছে (SCADA স্বাভাবিক কিন্তু অভিযোগ বেশি), তাই আগে যাচাই প্রয়োজন।")

    bn_parts.append(f"এই মূল্যায়নের ওপর আস্থা {bn_conf} ({int(round(f['confidence'] * 100))}%)। পরবর্তী নিরাপদ পদক্ষেপ: {bn_act}।")

    alternatives = [
        "Dispatch acoustic verification survey" if pattern != "billing_batch_artifact" else "Meter and billing batch reconciliation",
        "Defer excavation until physical loss is confirmed",
        "Check sensor telemetry health before field dispatch" if h["sensor_status"] != "live" else "Hold in queue for day-shift review",
    ]

    return {
        "english_summary": " ".join(en_lines),
        "bangla_summary": " ".join(bn_parts),
        "human_decision_boundary": human_decision,
        "alternatives_considered": alternatives,
    }
