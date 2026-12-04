"""Offline evaluation & scenario self-test harness (Master Plan Sections 47-48)."""

import sys
import tempfile
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import DEFAULT_EVAL_CLOCK, SCENARIOS_DIR  # noqa: E402
from app.db import fetch_dicts, get_connection, init_db, set_runtime_value  # noqa: E402
from app.ingest import ingest_metrics_rows, load_baseline_pack, read_csv_dicts  # noqa: E402
from app.roles.temporal import run_temporal_role  # noqa: E402
from app.scenarios import recompute_all_decisions, replay_scenario, reset_to_baseline  # noqa: E402

RESULTS = []


def check(name: str, cond: bool, detail: str = "") -> None:
    RESULTS.append((name, bool(cond), detail))
    mark = "PASS" if cond else "FAIL"
    print(f"  [{mark}] {name}" + (f"  — {detail}" if detail else ""))


def decisions_by_dma(ranked):
    return {d["dma_id"]: d for d in ranked}


def inject_holdout(conn, samples_dir: Path) -> None:
    rows = read_csv_dicts(samples_dir / "holdout_injection.csv")
    dmas = fetch_dicts(conn, "SELECT dma_id FROM dmas")
    valid = {d["dma_id"] for d in dmas}
    synthetic = []
    for r in rows:
        dma = r["dma_id"]
        last = conn.execute(
            "SELECT * FROM dma_metrics WHERE dma_id = ? AND is_generated = 0 ORDER BY ts DESC LIMIT 1",
            (dma,),
        ).fetchone()
        if not last:
            continue
        base_nf = float(last["night_flow_kl_h"])
        inj_nf = float(r["night_flow_kl_h"])
        delta = max(0.0, inj_nf - base_nf)
        synthetic.append({
            "dma_id": dma,
            "ts": r["ts"],
            "metered_consumption_kl": last["metered_consumption_kl"],
            "night_flow_kl_h": inj_nf,
            "inflow_kl": float(last["inflow_kl"]) + delta * 24.0,
            "data_quality_flags": "ok",
            "ground_truth_tag": r.get("ground_truth_tag", ""),
        })
    ingest_metrics_rows(conn, synthetic, "holdout_injection.csv", valid, log_ts=DEFAULT_EVAL_CLOCK)


def main() -> int:
    tmp = Path(tempfile.mkdtemp(prefix="project1_eval_")) / "eval.db"
    init_db(tmp)
    conn = get_connection(tmp)
    samples = Path(__file__).resolve().parent.parent / "data" / "samples"
    scenarios = Path(__file__).resolve().parent.parent / "data" / "scenarios"

    print("== 1. Baseline load + schema guard ==")
    summary = load_baseline_pack(conn, samples_dir=samples)
    conn.commit()
    check("8 DMAs loaded", summary["dmas"] == 8, f"dmas={summary['dmas']}")
    check("invalid_ingest.csv fully rejected", summary["invalid_ingest_accepted"] == 0, f"accepted={summary['invalid_ingest_accepted']}")

    reasons = {r["reason_code"] for r in fetch_dicts(conn, "SELECT reason_code FROM rejected_rows")}
    expected_reasons = {"negative_value", "invalid_timestamp", "unknown_dma", "invalid_flag", "non_numeric_value", "missing_required_id"}
    check("all 6 rejection reason codes present", expected_reasons.issubset(reasons), f"got={sorted(reasons)}")

    gen_days = fetch_dicts(conn, "SELECT DISTINCT generated_days FROM dma_metrics WHERE is_generated = 1")
    check("28-day synthetic baseline generated per DMA", len(gen_days) >= 1 and all(g["generated_days"] == 28 for g in gen_days))

    print("== 2. Offline holdout ground truth ==")
    inject_holdout(conn, samples)
    conn.commit()
    metrics = fetch_dicts(conn, "SELECT * FROM dma_metrics ORDER BY ts ASC, id ASC")
    by_dma = defaultdict(list)
    for m in metrics:
        by_dma[m["dma_id"]].append(m)
    temporal = run_temporal_role(by_dma)
    brd = temporal.get("DMA-BRD-005", {})
    utt = temporal.get("DMA-UTT-011", {})
    check("BRD-005 injected leak flagged (physical_leak_onset)", brd.get("pattern") == "physical_leak_onset", f"pattern={brd.get('pattern')} nf_z={brd.get('night_flow_z')}")
    check("BRD-005 under limited baseline (safety honesty)", brd.get("baseline_quality") == "limited", f"quality={brd.get('baseline_quality')}")
    check("UTT-011 negative control stays nominal", utt.get("pattern") == "nominal", f"pattern={utt.get('pattern')}")

    set_runtime_value(conn, "eval_clock", "2025-12-02T06:00:00Z")
    ranked_holdout = decisions_by_dma(recompute_all_decisions(conn))
    check("BRD-005 confidence capped <= 0.65 (limited baseline)", ranked_holdout["DMA-BRD-005"]["fusion"]["confidence"] <= 0.65)

    print("== 3. Ground-truth leak recall (offline only) ==")
    gt = fetch_dicts(conn, "SELECT DISTINCT dma_id FROM offline_ground_truth WHERE ground_truth_tag = 'physical_leak_onset'")
    gt_leak_dmas = {g["dma_id"] for g in gt}
    detected = {dma for dma in gt_leak_dmas if temporal.get(dma, {}).get("pattern") in ("physical_leak_onset", "combined_heat_and_leak")}
    check("all offline leak DMAs detected", gt_leak_dmas.issubset(detected), f"truth={sorted(gt_leak_dmas)} detected={sorted(detected)}")

    print("== 4. Scenario A — billing spike ==")
    reset_to_baseline(conn, samples_dir=samples); conn.commit()
    ranked = replay_scenario(conn, "A", samples_dir=samples, scenarios_dir=scenarios)["decisions"]; conn.commit()
    jtr = decisions_by_dma(ranked)["DMA-JTR-002"]
    check("A: JTR-002 classified billing_batch_artifact", jtr["pattern"] == "billing_batch_artifact", f"pattern={jtr['pattern']}")
    check("A: fusion state = billing_artifact (auto-dispatch blocked)", jtr["fusion"]["state"] == "billing_artifact" and jtr["fusion"]["auto_dispatch_blocked"])

    print("== 5. Scenario B — report flood vs flat SCADA ==")
    ranked = replay_scenario(conn, "B", samples_dir=samples, scenarios_dir=scenarios)["decisions"]; conn.commit()
    dhn = decisions_by_dma(ranked)["DMA-DHN-003"]
    check("B: DHN-003 citizen burst detected", dhn["roles"]["citizen"]["burst_detected"] is True, f"reports={dhn['roles']['citizen']['raw_report_count']}")
    check("B: fusion state = citizen_vs_scada", dhn["fusion"]["state"] == "citizen_vs_scada")
    check("B: confidence capped <= 0.50", dhn["fusion"]["confidence"] <= 0.50, f"conf={dhn['fusion']['confidence']}")

    print("== 6. Scenario C — stale / offline sensor safety caps ==")
    ranked = replay_scenario(conn, "C", samples_dir=samples, scenarios_dir=scenarios)["decisions"]; conn.commit()
    by = decisions_by_dma(ranked)
    check("C: GUL-014 sensor stale", by["DMA-GUL-014"]["roles"]["hydraulic"]["sensor_status"] == "stale")
    check("C: MDP-007 sensor offline", by["DMA-MDP-007"]["roles"]["hydraulic"]["sensor_status"] == "offline")
    check("C: GUL-014 confidence <= 0.60", by["DMA-GUL-014"]["fusion"]["confidence"] <= 0.60, f"conf={by['DMA-GUL-014']['fusion']['confidence']}")
    check("C: MDP-007 confidence <= 0.45", by["DMA-MDP-007"]["fusion"]["confidence"] <= 0.45, f"conf={by['DMA-MDP-007']['fusion']['confidence']}")
    check("C: DHN-003 sensor stays live", by["DMA-DHN-003"]["roles"]["hydraulic"]["sensor_status"] == "live")
    check("C: no DMA shows HIGH confidence under global degraded", all(d["fusion"]["confidence_label"] != "HIGH" for d in ranked))

    print("== 7. Scenario B+C stacked ==")
    ranked_bc = decisions_by_dma(replay_scenario(conn, "B+C", samples_dir=samples, scenarios_dir=scenarios)["decisions"]); conn.commit()
    check("B+C: DHN-003 citizen_vs_scada & GUL-014 stale", ranked_bc["DMA-DHN-003"]["fusion"]["state"] == "citizen_vs_scada" and ranked_bc["DMA-GUL-014"]["data_quality"]["pressure"] == "stale")

    print("== 8. Scenario D — combined heat + leak ranking ==")
    ranked_d = decisions_by_dma(replay_scenario(conn, "D", samples_dir=samples, scenarios_dir=scenarios)["decisions"]); conn.commit()
    mdp = ranked_d["DMA-MDP-007"]
    check("D: MDP-007 flagged as combined_heat_and_leak", mdp["pattern"] == "combined_heat_and_leak", f"pattern={mdp['pattern']}")
    check("D: MDP-007 ranked #1", mdp["rank"] == 1, f"rank={mdp['rank']}")

    print("== 9. Scenario E — work-order closure + normalization ==")
    reset_to_baseline(conn, samples_dir=samples); conn.commit()
    ranked_e = decisions_by_dma(replay_scenario(conn, "E", samples_dir=samples, scenarios_dir=scenarios)["decisions"]); conn.commit()
    case = conn.execute("SELECT status, owner FROM cases WHERE case_id = 'CASE-GUL-014'").fetchone()
    check("E: CASE-GUL-014 auto-closed preserving owner", case and case["status"] == "CLOSED" and case["owner"] == "crew_lead_night")
    audit = fetch_dicts(conn, "SELECT event FROM audit_log WHERE case_id = 'CASE-GUL-014'")
    check("E: WO_CLOSED recorded in audit", any(a["event"] == "WO_CLOSED" for a in audit))
    check("E: GUL-014 pattern normalizing/nominal", ranked_e["DMA-GUL-014"]["pattern"] in ("metrics_normalizing", "nominal"))

    conn.commit()
    conn.close()

    passed = sum(1 for _, ok, _ in RESULTS if ok)
    total = len(RESULTS)
    print(f"\n==== EVALUATION: {passed}/{total} checks passed ====")
    return 0 if passed == total else 1


if __name__ == "__main__":
    sys.exit(main())
