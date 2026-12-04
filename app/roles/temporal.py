"""Intelligence Role 1: Temporal / NRW Anomaly & Signature Classifier."""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from app.config import ARTIFACTS_DIR


class T4ArtifactInferencer:
    """Pure-NumPy loader for MLP weights trained on Kaggle T4 GPU (zero runtime PyTorch needed)."""

    def __init__(self, weights_path: Optional[Path] = None):
        self.weights_path = Path(weights_path or (ARTIFACTS_DIR / "t4_risk_model.npz"))
        self.loaded = False
        self.weights: Dict[str, np.ndarray] = {}
        self.try_load()

    def try_load(self) -> bool:
        if not self.weights_path.exists():
            self.loaded = False
            return False
        try:
            data = np.load(str(self.weights_path), allow_pickle=False)
            self.weights = {k: data[k] for k in data.files}
            self.loaded = all(
                k in self.weights for k in ("mean", "std", "W1", "b1", "W2", "b2", "W_cls", "b_cls", "W_nrw", "b_nrw")
            )
            return self.loaded
        except Exception:
            self.loaded = False
            return False

    def predict(self, features: np.ndarray) -> Optional[Dict[str, Any]]:
        if not self.loaded:
            return None
        x = (features - self.weights["mean"]) / np.maximum(self.weights["std"], 1e-6)
        h1 = np.maximum(0.0, x @ self.weights["W1"] + self.weights["b1"])
        h2 = np.maximum(0.0, h1 @ self.weights["W2"] + self.weights["b2"])
        logits = h2 @ self.weights["W_cls"] + self.weights["b_cls"]
        logits = logits - np.max(logits)
        probs = np.exp(logits) / np.sum(np.exp(logits))
        nrw_kl = float(max(0.0, (h2 @ self.weights["W_nrw"] + self.weights["b_nrw"])[0]))
        return {
            "leak_prob": float(probs[1]),
            "artifact_prob": float(probs[2]),
            "surge_prob": float(probs[3]),
            "predicted_nrw_kl": round(nrw_kl, 1),
        }


_T4_MODEL = T4ArtifactInferencer()


def _mad_z(value: float, series: List[float], floor_scale: float) -> float:
    arr = np.array(series, dtype=float)
    med = float(np.median(arr))
    mad = float(np.median(np.abs(arr - med))) * 1.4826
    scale = max(mad, floor_scale)
    return (value - med) / scale


def run_temporal_role(
    metrics_by_dma: Dict[str, List[Dict[str, Any]]],
    model_down: bool = False,
) -> Dict[str, Dict[str, Any]]:
    """
    Detect NRW patterns per DMA strictly using non-contaminated healthy baseline rows.
    Never reads ground_truth_tag.
    """
    results: Dict[str, Dict[str, Any]] = {}
    if not model_down and not _T4_MODEL.loaded:
        _T4_MODEL.try_load()

    for dma_id, rows in metrics_by_dma.items():
        if not rows:
            continue
        sorted_rows = sorted(rows, key=lambda r: r["ts"])

        gen_rows = [r for r in sorted_rows if r["is_generated"] == 1]
        obs_rows = [r for r in sorted_rows if r["is_generated"] == 0]

        healthy_base = list(gen_rows)
        if obs_rows:
            first_obs = obs_rows[0]
            first_flags = json.loads(first_obs["data_quality_flags"])
            if "billing_batch" not in first_flags and (first_obs["inflow_kl"] - first_obs["metered_consumption_kl"]) >= 0:
                healthy_base.append(first_obs)
        if not healthy_base:
            healthy_base = sorted_rows[:1]

        base_nf = [float(r["night_flow_kl_h"]) for r in healthy_base]
        base_inflow = [float(r["inflow_kl"]) for r in healthy_base]
        base_metered = [float(r["metered_consumption_kl"]) for r in healthy_base]
        base_loss = [float(r["inflow_kl"]) - float(r["metered_consumption_kl"]) for r in healthy_base]

        base_nf_med = float(np.median(base_nf))
        base_inflow_med = float(np.median(base_inflow))
        base_metered_med = float(np.median(base_metered))
        base_loss_med = float(np.median(base_loss))

        latest = obs_rows[-1] if obs_rows else sorted_rows[-1]
        prev_obs = obs_rows[-2] if len(obs_rows) >= 2 else healthy_base[-1]

        latest_flags = json.loads(latest["data_quality_flags"])
        latest_nf = float(latest["night_flow_kl_h"])
        latest_inflow = float(latest["inflow_kl"])
        latest_metered = float(latest["metered_consumption_kl"])
        latest_loss = latest_inflow - latest_metered

        prev_nf = float(prev_obs["night_flow_kl_h"])
        prev_inflow = float(prev_obs["inflow_kl"])
        prev_metered = float(prev_obs["metered_consumption_kl"])
        prev_loss = prev_inflow - prev_metered

        nf_z = _mad_z(latest_nf, base_nf, floor_scale=max(0.35, base_nf_med * 0.02))
        al_z = _mad_z(latest_loss, base_loss, floor_scale=max(2.5, abs(base_loss_med) * 0.12))

        nf_std_est = max(0.3, float(np.std(base_nf)) if len(base_nf) > 1 else base_nf_med * 0.02)
        cusum = 0.0
        for r in obs_rows:
            r_flags = json.loads(r["data_quality_flags"])
            if "billing_batch" in r_flags:
                continue
            step = (float(r["night_flow_kl_h"]) - base_nf_med) - 0.5 * nf_std_est
            cusum = max(0.0, cusum + step)
        cusum_signal = cusum > (2.5 * nf_std_est)

        inflow_pct = ((latest_inflow - base_inflow_med) / max(base_inflow_med, 1.0)) * 100.0
        metered_pct = ((latest_metered - base_metered_med) / max(base_metered_med, 1.0)) * 100.0
        nf_pct = ((latest_nf - base_nf_med) / max(base_nf_med, 1.0)) * 100.0

        day_inflow_jump = ((latest_inflow - prev_inflow) / max(prev_inflow, 1.0)) * 100.0
        day_metered_jump = ((latest_metered - prev_metered) / max(prev_metered, 1.0)) * 100.0
        day_nf_drop = prev_nf - latest_nf
        day_loss_drop = prev_loss - latest_loss

        patterns: List[str] = []
        evidence: List[str] = []

        is_billing_artifact = ("billing_batch" in latest_flags) or (latest_loss < 0 and nf_z < 1.5)
        is_pure_heat_surge = (
            not is_billing_artifact
            and inflow_pct >= 5.0
            and metered_pct >= 5.0
            and nf_z < 1.5
            and abs(al_z) < 2.0
        )
        is_co_heat_surge = (
            not is_billing_artifact
            and day_inflow_jump >= 4.5
            and day_metered_jump >= 4.5
            and abs(latest_nf - prev_nf) <= 0.6
        )
        is_leak = (
            not is_billing_artifact
            and ((nf_z >= 2.0 or cusum_signal) and (al_z >= 2.0 or nf_z >= 3.5) and latest_loss > 0)
        )
        is_normalizing = (
            len(obs_rows) >= 2
            and day_nf_drop >= 1.5
            and day_loss_drop >= 20.0
            and nf_z < 2.2
        )

        if is_billing_artifact:
            patterns.append("billing_batch_artifact")
            primary_pattern = "billing_batch_artifact"
            temporal_score = 0.08
            evidence.append(
                f"Billing-batch artifact signature: apparent loss is {latest_loss:.1f} kL with night flow near baseline ({nf_pct:+.1f}%)"
            )
            evidence.append("Leak escalation suppressed; route to meter/billing audit")
        elif is_normalizing:
            patterns.append("metrics_normalizing")
            primary_pattern = "metrics_normalizing"
            temporal_score = 0.16
            evidence.append(
                f"Night flow normalized from {prev_nf:.1f} to {latest_nf:.1f} kL/h and apparent loss narrowed by {day_loss_drop:.1f} kL"
            )
        elif is_leak and is_co_heat_surge:
            patterns.extend(["physical_leak_onset", "heat_demand_surge"])
            primary_pattern = "combined_heat_and_leak"
            temporal_score = min(0.96, 0.56 + 0.03 * min(nf_z, 8.0) + 0.025 * min(al_z, 8.0))
            evidence.append(
                f"Sustained physical loss: night flow +{nf_pct:.1f}% vs 28d baseline (z={nf_z:.2f}), apparent loss {latest_loss:.1f} kL (z={al_z:.2f})"
            )
            evidence.append(
                f"Co-occurring demand surge: metered consumption rose +{day_metered_jump:.1f}% and inflow +{day_inflow_jump:.1f}% while night flow stayed near {latest_nf:.1f} kL/h"
            )
        elif is_leak:
            patterns.append("physical_leak_onset")
            primary_pattern = "physical_leak_onset"
            temporal_score = min(0.94, 0.44 + 0.025 * min(max(nf_z, 0.0), 10.0) + 0.02 * min(max(al_z, 0.0), 8.0))
            if cusum_signal:
                temporal_score = min(0.95, temporal_score + 0.05)
            evidence.append(
                f"Night flow elevated +{nf_pct:.1f}% vs 28d baseline ({latest_nf:.1f} vs {base_nf_med:.1f} kL/h, MAD z={nf_z:.2f})"
            )
            evidence.append(
                f"Apparent loss widened to {latest_loss:.1f} kL (baseline {base_loss_med:.1f} kL, MAD z={al_z:.2f})"
            )
        elif is_pure_heat_surge:
            patterns.append("heat_demand_surge")
            primary_pattern = "heat_demand_surge"
            temporal_score = 0.22
            evidence.append(
                f"Demand surge pattern: inflow (+{inflow_pct:.1f}%) and metered (+{metered_pct:.1f}%) rose together while night flow remained flat ({nf_pct:+.1f}%)"
            )
        else:
            patterns.append("nominal")
            primary_pattern = "nominal"
            temporal_score = min(0.25, max(0.04, 0.04 * max(0.0, nf_z)))
            evidence.append(
                f"Within 28d baseline range (night flow {latest_nf:.1f} kL/h, apparent loss {latest_loss:.1f} kL)"
            )

        t4_pred = None
        t4_used = False
        if not model_down and _T4_MODEL.loaded:
            feat_vec = np.array(
                [nf_z, al_z, nf_pct, inflow_pct, metered_pct, 1.0 if cusum_signal else 0.0, 1.0 if "billing_batch" in latest_flags else 0.0],
                dtype=float,
            )
            t4_pred = _T4_MODEL.predict(feat_vec)
            if t4_pred is not None:
                t4_used = True
                if not is_billing_artifact and not is_normalizing:
                    temporal_score = 0.80 * temporal_score + 0.20 * t4_pred["leak_prob"]
                evidence.append(
                    f"T4-trained risk model auxiliary probability: leak={t4_pred['leak_prob']:.2f}, est_loss={t4_pred['predicted_nrw_kl']} kL/d"
                )

        excess_loss_kl = max(0.0, latest_loss - base_loss_med)
        excess_nf_kl = max(0.0, (latest_nf - base_nf_med) * 24.0)
        est_nrw_kl = round(max(excess_loss_kl, excess_nf_kl), 1)

        obs_days_count = len({r["ts"][:10] for r in obs_rows})
        gen_days_count = len(gen_rows)
        bq = "high" if obs_days_count >= 20 else ("medium" if obs_days_count >= 3 else "limited")

        results[dma_id] = {
            "temporal_score": round(min(1.0, max(0.0, temporal_score)), 3),
            "pattern": primary_pattern,
            "patterns": patterns,
            "night_flow_z": round(nf_z, 2),
            "apparent_loss_z": round(al_z, 2),
            "night_flow_uplift_pct": round(nf_pct, 1),
            "apparent_loss_kl": round(latest_loss, 1),
            "baseline_apparent_loss_kl": round(base_loss_med, 1),
            "latest_night_flow_kl_h": round(latest_nf, 2),
            "baseline_night_flow_kl_h": round(base_nf_med, 2),
            "latest_inflow_kl": round(latest_inflow, 1),
            "latest_metered_kl": round(latest_metered, 1),
            "latest_ts": latest["ts"],
            "latest_flags": latest_flags,
            "overlay_timestamp": latest.get("overlay_timestamp"),
            "cusum_signal": bool(cusum_signal),
            "est_nrw_kl_day": est_nrw_kl,
            "observed_days": obs_days_count,
            "generated_days": gen_days_count,
            "baseline_quality": bq,
            "t4_model_used": t4_used,
            "t4_prediction": t4_pred,
            "evidence": evidence,
        }

    return results
