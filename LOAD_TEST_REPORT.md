# Load Test Report (`LOAD_TEST_REPORT.md`)

## 1. Method & Test Configuration
- **Script:** `scripts/load_test.py`
- **Target API Path:** `GET /api/v1/prioritize` (serves precomputed Central Decision objects from SQLite `decisions_cache`)
- **Server Runtime:** `uvicorn app.main:app` with Kaggle T4-trained artifact (`artifacts/t4_risk_model.npz`) loaded (`t4_artifact_loaded: true`)
- **Concurrency:** `20` concurrent worker threads (`ThreadPoolExecutor`)
- **Volume:** `10` warm-up requests + `50` requests per worker = **`1,000` measured requests**

## 2. Observed Results (Post-Merge with T4 Artifact Active)

| Metric | Measured Result |
|---|---:|
| **Total Requests** | `1,000` |
| **Errors / Error Rate** | `0` (`0.00%`) |
| **Wall Time** | `3.81 s` |
| **Throughput** | `262.5 req/s` |
| **Client p50 Latency** | `73.8 ms` |
| **Client p95 Latency** | `100.0 ms` |
| **Client p99 Latency** | `125.2 ms` |
| **Client Max Latency** | `143.7 ms` |
| **Client Mean Latency** | `75.4 ms` |
| **Server `/metrics` p50 Latency** | `42.02 ms` |
| **Server `/metrics` p95 Latency** | `63.89 ms` |
| **Server `/metrics` Max Latency** | `103.41 ms` |

## 3. Command to Reproduce
```powershell
cd C:\Users\fomal\Downloads\project\project1
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
# In a second terminal:
python scripts/load_test.py --url http://127.0.0.1:8000/api/v1/prioritize --workers 20 --requests 50
```
