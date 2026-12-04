# Data Methodology Note (`DATA_NOTE.md`)

## 1. Starter Data Overview & 28-Day Backward Extension
- `data/samples/dma_metrics.csv` contains **4 observed days** (`2025-11-28` to `2025-12-01`) for `DMA-GUL-014`, `DMA-DHN-003`, and `DMA-MDP-007`, and **1 observed day** (`2025-12-01`) for the remaining 5 DMAs (`DMA-JTR-002`, `DMA-UTT-011`, `DMA-BRD-005`, `DMA-MOT-012`, `DMA-MDP-019`).
- **28-Day Backward Extension (`is_generated = 1`):** `app/ingest.py` selects each DMA's earliest healthy observation (skipping `billing_batch` or negative apparent loss) and synthesizes 28 prior days backwards (`anchor_ts - 28 days` to `anchor_ts - 1 day`) with deterministic per-DMA seeding (`sha256(dma_id)`), Dhaka weekend demand shifts, small Gaussian variation, and physical consistency (`night_flow_kl_h < inflow_kl / 24`).
- Original starter rows keep `is_generated = 0` untouched.

## 2. Baseline Quality & Contamination Protection
- `observed_days`, `generated_days`, and `baseline_quality` (`high >= 20`, `medium >= 3`, `limited < 3`) are tracked per DMA.
- DMAs with `baseline_quality == "limited"` are capped at `confidence <= 0.65`.
- Temporal MAD z-scores and CUSUM compare current observations strictly against the healthy baseline window (`is_generated = 1` + healthy anchor) so active leaks never absorb into normal statistics.

## 3. Holdout Validation Augmentation (`holdout_injection.csv`)
- `holdout_injection.csv` supplies `dma_id`, `ts`, `night_flow_kl_h`, and offline `ground_truth_tag` without `metered_consumption_kl` or `inflow_kl`.
- In `scripts/eval.py` (offline validation only), missing `metered_consumption_kl` is filled from each DMA's last valid day and `inflow_kl` is incremented proportionally with night-flow delta (`delta * 24.0`).
- Validation confirms `DMA-BRD-005` triggers `physical_leak_onset` with `limited` baseline confidence (`<= 0.65`), while negative control `DMA-UTT-011` remains `nominal`.

## 4. Offline Ground Truth & Kaggle T4 Synthetic Training
- `ground_truth_tag` is stored exclusively in `offline_ground_truth` and never accessed by runtime inference, fusion, or ranking.
- `scripts/kaggle_t4_train.py` generates 6,000 multi-regime feature samples (`healthy`, `physical_leak_onset`, `billing_batch_artifact`, `heat_demand_surge`) to train an auxiliary PyTorch model on Kaggle T4 GPU and exports pure-NumPy weights (`artifacts/t4_risk_model.npz`).

## 5. Scenario Behavior & Known Limitations
- **Scenario A:** Negative apparent loss (`-150.0 kL`) + `billing_batch` suppresses leak escalation on `DMA-JTR-002`.
- **Scenario B:** 10 Bangla/English burst reports cluster against flat SCADA on `DMA-DHN-003`, triggering `citizen_vs_scada`, `verification_first = true`, and confidence `<= 0.50`.
- **Scenario C:** Flag-only overlays retain last known readings and original observation timestamps alongside the `18:00:00Z` overlay timestamp, capping `stale <= 0.60`, `offline <= 0.45`, and globally degraded live DMAs `<= 0.65`.
- **Scenario D:** Multi-cause `combined_heat_and_leak` signature elevates `DMA-MDP-007` to rank `#1`.
- **Scenario E:** System transition `wo_closed` closes `CASE-GUL-014` (`WO-8831`) preserving owner `crew_lead_night`, ingests normalized metrics, and refreshes rank.
- **Limitations:** Single-day starter DMAs rely heavily on synthetic 28-day history (`limited` baseline); ambiguous text like bare `"Mirpur"` flags `needs_geo_review = 1` instead of guessing.
