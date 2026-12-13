# Water Loss & Leak Prioritization Command Platform

![Python](https://img.shields.io/badge/Python-3.11%2B-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-CPU--First-009688)
![Pytest](https://img.shields.io/badge/Pytest-8%2F8%20Passed-2ea44f)
![Eval Harness](https://img.shields.io/badge/Eval%20Harness-26%2F26%20Passed-2ea44f)
![Load Test](https://img.shields.io/badge/Load%20Test-1%2C000%20req%20%7C%200%25%20err%20%7C%20262.5%20req%2Fs-blueviolet)
![Kaggle T4](https://img.shields.io/badge/Kaggle%20T4%20Model-99.83%25%20Val%20Acc-orange)

A human-in-the-loop operations command platform for city water utilities (modeled for Dhaka WASA District Metering Areas) that turns noisy meters, pressure sensors, work orders, and bilingual citizen reports into **safe, explained, crew-constrained repair priorities**.

---

## 🎬 Demo Video

https://github.com/user-attachments/assets/badb8b13-f9b9-446b-aa41-af778dad641f

▶️ **[Download the full-quality video (MP4)](media/neurahack-demofinal.mp4)**

---

## Whole System Workflow

![NeuraHack 2026 Whole System Diagram](NeuraHack_2026_Workflow_Diagram.png)

---

## Core Problems Solved

City water control rooms face high **Non-Revenue Water (NRW)** with limited night field crews (for example, `CREW-N1` can inspect **2 sites per night shift**) and imperfect data:

1. **Short 1–4 Day History:** Starter telemetry covers only 1–4 days per DMA. Generating future days from an active leak contaminates normal baselines.
2. **False Alarms:** Billing-cycle adjustments inflate metered readings (negative apparent loss — **Scenario A**), and hot-weather demand lifts inflow and consumption together while night flow stays flat (**Scenario D**).
3. **Noisy Multilingual Citizen Reports:** Duplicate social posts arrive in **Bangla, English, and Banglish**, often without GPS or with ambiguous zone names like `"Mirpur"` (**Scenario B**).
4. **Delayed or Offline Sensors:** Telemetry feeds go `stale` or `offline` during incidents (**Scenario C**); an overconfident AI dispatches crews to the wrong zone.
5. **Broken Input Feeds & Accountability:** Malformed CSV rows (`invalid_ingest.csv`) must never crash scoring, and repair cases require strict ownership and safe wording.

---

## Architecture & Key Design Choices

| Layer | Module(s) | What It Does |
|---|---|---|
| **Ingest & Schema Guard** | [`app/ingest.py`](app/ingest.py) | Pydantic validation rejects malformed timestamps, negative volumes, and unknown DMAs into `rejected_rows` (6/6 blocked from `data/samples/invalid_ingest.csv`). Isolates `ground_truth_tag` offline. |
| **28-Day Backward Baseline** | [`app/ingest.py`](app/ingest.py) | Generates **28 synthetic healthy days backward** (`is_generated = 1`) from each DMA's earliest clean day so active leaks never pollute normal statistics. Caps 1-day zones (`limited` baseline $\le 0.65$). |
| **Role 1 — Temporal & NRW AI** | [`app/roles/temporal.py`](app/roles/temporal.py) | Robust Median/MAD Z-scores + one-sided CUSUM on `night_flow_kl_h` and `apparent_loss = inflow_kl - metered_consumption_kl`, blended with pure-NumPy weights trained on Kaggle T4 GPU ([`artifacts/t4_risk_model.npz`](artifacts/t4_risk_model.npz)). |
| **Role 2 — Hydraulic & Telemetry** | [`app/roles/hydraulic.py`](app/roles/hydraulic.py) | Evaluates `pressure_kpa` drops, sensor freshness (`live`/`stale`/`offline` + age in minutes), and open work-order age without double-counting SLA urgency. |
| **Role 3 — Bilingual Citizen NLP** | [`app/roles/citizen.py`](app/roles/citizen.py) | Normalizes Bangla, Banglish, and English phrases, merges bursts in 60-minute windows using character `char_wb` TF-IDF (or optional T4 MiniLM), maps landmarks, and flags bare `"Mirpur"` for geo-review. |
| **Safety Policy Fusion Gate** | [`app/fusion.py`](app/fusion.py), [`app/config.py`](app/config.py) | Enforces conflict resolution and hard trust caps: `STALE <= 0.60`, `OFFLINE <= 0.45`, `CONFLICT <= 0.50`, `ROLE_DOWN <= 0.60`, `LIMITED_BASELINE <= 0.65`. Blocks auto-dispatch on degraded/conflicting signals. |
| **Crew-Aware Ranker & Fallback** | [`app/roles/ranker.py`](app/roles/ranker.py) | Computes 0–100 urgency across 7 visible factors (critical sites, SLA, volume lost, reports, crew readiness) for `CREW-N1` (2 slots) and switches automatically to a deterministic fallback if `model_down` is active. |
| **Fact-Bound EN/বাংলা Explainer** | [`app/explainer.py`](app/explainer.py) | Generates English and Bengali operational summaries strictly from stored metrics and safety flags — zero invented readings and zero punitive "theft proof" verdicts. |
| **Case State Machine & UI** | [`app/state_machine.py`](app/state_machine.py), [`static/index.html`](static/index.html) | Enforces `ASSIGNED -> ACKNOWLEDGED -> IN_PROGRESS -> RESOLVED` transitions (`HTTP 400` on illegal jumps), handles `WO_CLOSED` in Scenario E preserving owner, and serves a **zero-CDN** dashboard with SVG map and 28-day chart. |

![System Architecture Diagram](architecture.png)

---

## Quick Start

### 1. Local Python (CPU-First)
```bash
pip install -r requirements.txt
python -m uvicorn app.main:app --host 0.0.0.0 --port 8000 --proxy-headers
```
Open `http://127.0.0.1:8000`.

### 2. Docker Compose
```bash
docker compose up --build
```
The container exposes port `8000` with a built-in `/health` check and runs 100% CPU-only (`ENABLE_MINILM=false`, zero runtime PyTorch dependency).

### 3. Deploy to Cloud / Share Public URL
* **Render:** Ready via [`render.yaml`](render.yaml)
* **Railway / Heroku:** Ready via [`Procfile`](Procfile)
* **Docker / Hugging Face Spaces:** [`Dockerfile`](Dockerfile) automatically respects `${PORT:-8000}` and `--proxy-headers`
* **Windows Instant Public Tunnel:**
  ```powershell
  powershell -ExecutionPolicy Bypass -File scripts\share_public.ps1
  ```

### 4. Optional Kaggle T4 GPU Training & NumPy Export
```bash
pip install -r requirements-kaggle-t4.txt
python scripts/kaggle_t4_train.py
```
This trains a multi-task PyTorch MLP on 6,000 synthetic multi-regime samples on CUDA (`val_accuracy = 0.9983`, `val_nrw_mae = 11.37 kL/d` in `4.192s`), benchmarks multilingual MiniLM (`BN<->EN` duplicate cosine similarity `= 0.579`), and exports pure-NumPy weights to [`artifacts/t4_risk_model.npz`](artifacts/t4_risk_model.npz) + [`artifacts/t4_training_report.json`](artifacts/t4_training_report.json).

---

## API Endpoints

| Method & Path | Purpose |
|---|---|
| `GET /` | Zero-CDN Operator Command UI (Queue, Ward Map, 28d Trend, Health/Audit tabs) |
| `GET /health` | Database connectivity, sensor freshness, active scenario, role status, `t4_artifact_loaded` |
| `GET /metrics` | Request count, error count, p50/p95/max latency, rejected ingest count, case/audit counts |
| `GET /api/v1/prioritize` | Precomputed ranked Central Decisions cached in SQLite |
| `POST /api/v1/ingest` | Schema-strict runtime ingest (`metrics` or `citizen_reports`) |
| `POST /api/v1/scenarios/{id}/replay` | Replay Scenarios `A`, `B`, `C`, `B+C`, `D`, `E` |
| `POST /api/v1/scenarios/reset` | Restore pristine 8-DMA starter + 28-day backward baseline |
| `POST /api/v1/resilience/fault` | Toggle live `citizen_nlp_down` and `model_down` fault injection |
| `POST /api/v1/cases/{case_id}/transition` | Enforce case workflow transitions (`400` on invalid jumps) |
| `GET /api/v1/audit/export` | Export full case and audit history JSON |

---

## Verification & Load Test Results

Run the automated test suite and scenario evaluation harness:
```bash
python -m pytest -v
python scripts/eval.py
python scripts/load_test.py --url http://127.0.0.1:8000/api/v1/prioritize --workers 20 --requests 50
```

| Check | Result | Notes |
|---|---|---|
| `python -m pytest -v` | **8/8 passed** | Covers health/metrics, invalid ingest blocking, 28d baseline, Scenarios A–E & B+C, case state machine, fault toggles, EN/বাংলা summaries |
| `python scripts/eval.py` | **26/26 checks passed** | Verifies schema guard, offline holdout recall (`DMA-BRD-005`, `DMA-GUL-014`, `DMA-MDP-007`), safety caps, ranking, and `WO_CLOSED` |
| Concurrent Load Test ([`LOAD_TEST_REPORT.md`](LOAD_TEST_REPORT.md)) | **1,000 requests, 0 errors (0.00%)** | `20` workers $\times$ `50` reqs on `GET /api/v1/prioritize` with `t4_risk_model.npz` loaded: **262.5 req/s**, client `p50 = 73.8 ms`, `p95 = 100.0 ms`, `p99 = 125.2 ms`, `max = 143.7 ms` |

---

## Documentation

* [`DATA_NOTE.md`](DATA_NOTE.md) — Starter dataset notes, 28-day backward generation rules, and synthetic assumptions
* [`RESPONSIBLE_DESIGN.md`](RESPONSIBLE_DESIGN.md) — Human-in-the-loop guardrails, safety caps, and non-punitive wording rules
* [`LOAD_TEST_REPORT.md`](LOAD_TEST_REPORT.md) — Concurrent benchmark method and observed server/client percentiles
* [`EXECUTION_PLAN.md`](EXECUTION_PLAN.md) — Engineering implementation plan and architecture specification

---

## Repository Layout

```text
.
├── app/
│   ├── roles/
│   │   ├── temporal.py       # Night-flow MAD-Z, CUSUM + T4 NumPy inference
│   │   ├── hydraulic.py      # Pressure events, sensor age, work-order health
│   │   ├── citizen.py        # Bangla/English/Banglish TF-IDF clustering & gazetteer
│   │   └── ranker.py         # 7-factor urgency ranker + deterministic fallback
│   ├── config.py             # Policy caps & thresholds
│   ├── db.py                 # SQLite WAL helpers
│   ├── explainer.py          # Fact-bound EN / বাংলা summaries
│   ├── fusion.py             # Conflict detection & uncertainty caps
│   ├── ingest.py             # Pydantic validation & 28d backward generator
│   ├── main.py               # FastAPI server, CORS, /health, /metrics
│   ├── scenarios.py          # Scenarios A–E & B+C replay engine
│   └── state_machine.py      # Strict case transition workflow & audit log
├── artifacts/
│   ├── t4_risk_model.npz
│   └── t4_training_report.json
├── data/                     # Samples, schemas & scenarios A–E
├── scripts/
│   ├── eval.py
│   ├── kaggle_t4_train.py
│   ├── load_test.py
│   └── share_public.ps1
├── static/index.html         # Zero-CDN operator dashboard UI
├── tests/test_core.py
├── Dockerfile
├── docker-compose.yml
├── Procfile
├── render.yaml
└── requirements.txt
```
