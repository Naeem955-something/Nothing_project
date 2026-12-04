# Model Artifacts

This directory holds the **optional** GPU-trained model artifact consumed at runtime by
`app/roles/temporal.py::T4ArtifactInferencer`.

## Files

| File | Produced by | Required? |
|------|-------------|-----------|
| `t4_risk_model.npz` | `scripts/kaggle_t4_train.py` (Kaggle T4 / local GPU) | No — the app is **CPU-first** and runs deterministic statistical detection when this file is absent. |
| `t4_training_report.json` | `scripts/kaggle_t4_train.py` | Optional training + MiniLM cross-script validation summary. |

## `.npz` contract (must match `app/roles/temporal.py`)

Keys:
- `mean`, `std` — feature normalization, shape `(7,)`
- `W1`, `b1` — hidden layer 1, shapes `(7, 32)`, `(32,)`
- `W2`, `b2` — hidden layer 2, shapes `(32, 16)`, `(16,)`
- `W_cls`, `b_cls` — 4-class head, shapes `(16, 4)`, `(4,)`
- `W_nrw`, `b_nrw` — NRW kL/day regression head, shapes `(16, 1)`, `(1,)`

Feature vector order:
`[night_flow_z, apparent_loss_z, night_flow_uplift_pct, inflow_pct, metered_pct, cusum_signal, billing_batch_flag]`

Class order: `0=healthy, 1=physical_leak_onset, 2=billing_batch_artifact, 3=heat_demand_surge`.
