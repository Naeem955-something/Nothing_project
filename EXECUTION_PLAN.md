# NeuraHack 2026 — Step-by-Step Execution Plan & Kaggle T4 Merge Guide

## 1. Where Each Part Runs & How Everything Merges

```text
[1] KAGGLE FREE T4 GPU (Model Training & Cross-Lingual Benchmark)
    Run inside Kaggle Notebook (Accelerator = GPU T4):
      pip install -r requirements-kaggle-t4.txt
      python scripts/kaggle_t4_train.py
    Produces:
      - artifacts/t4_risk_model.npz       (PyTorch MLP weights exported as pure NumPy)
      - artifacts/t4_training_report.json (Validation accuracy, NRW MAE, MiniLM benchmark)
          │
          ▼  (Copy artifacts/ back into project1/artifacts/)
[2] LOCAL / DOCKER CPU COMMAND PLATFORM (Zero Torch/GPU Required)
    Run: docker compose up --build   (or uvicorn app.main:app --host 127.0.0.1 --port 8000)
    Loads:
      - data/ (Data_Pack samples, scenarios, schemas)
      - artifacts/t4_risk_model.npz (pure-NumPy <1ms inference, automatic fallback if absent)
    Serves:
      - Offline Operator UI (http://localhost:8000)
      - REST API (/api/v1/prioritize, /ingest, /scenarios, /cases, /health, /metrics)
          │
          ▼
[3] VERIFICATION & LIVE DEMO
    - pytest -v
    - python scripts/eval.py
    - python scripts/load_test.py --url http://127.0.0.1:8000/api/v1/prioritize --workers 20 --requests 50
```

## 2. Step-by-Step Build & Execution Sequence

### Step A — Train Model on Kaggle Free T4 GPU
1. Upload `project1/` (or zip it) to a Kaggle Notebook with **Accelerator = GPU T4 x1** (or T4 x2).
2. Run:
   ```bash
   !pip install -q -r requirements-kaggle-t4.txt
   !python scripts/kaggle_t4_train.py
   ```
3. Download `artifacts/t4_risk_model.npz` and `artifacts/t4_training_report.json` from Kaggle.

### Step B — Merge T4 Artifacts into `project1`
Place the downloaded files in `C:\Users\fomal\Downloads\project\project1\artifacts\`.
On boot, `app/roles/temporal.py` (`T4ArtifactInferencer`) detects `t4_risk_model.npz` automatically using **pure NumPy (`<1 ms`, zero PyTorch needed in Docker)** and surfaces `t4_artifact_loaded: true` in `/health`.

### Step C — Run & Deploy
- **Local Python:**
  ```powershell
  cd C:\Users\fomal\Downloads\project\project1
  python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
  ```
- **Docker Compose (Clean-Machine Reproducible Deploy):**
  ```bash
  cd project1
  docker compose up --build
  ```
- **Optional Live Demo Straight from Kaggle T4:**
  ```bash
  !ENABLE_MINILM=true uvicorn app.main:app --host 0.0.0.0 --port 8000 &
  !wget -q https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 -O cloudflared && chmod +x cloudflared
  !./cloudflared tunnel --url http://localhost:8000
  ```

### Step D — Pre-Demo Validation Commands
```bash
pytest -v
python scripts/eval.py
python scripts/load_test.py --url http://127.0.0.1:8000/api/v1/prioritize --workers 20 --requests 50
```
