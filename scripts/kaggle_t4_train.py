#!/usr/bin/env python3
"""
Kaggle T4 GPU Model Training & Multilingual Embedding Benchmark Script.

Run on Kaggle Free T4 GPU:
  pip install -r requirements-kaggle-t4.txt
  python scripts/kaggle_t4_train.py

Exports pure-NumPy weights (artifacts/t4_risk_model.npz) and benchmark JSON
(artifacts/t4_training_report.json) so the CPU-first FastAPI/Docker container
can load and serve T4-trained inference with zero PyTorch runtime dependency.
"""

import csv
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
ARTIFACTS_DIR = ROOT / "artifacts"
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)


def generate_synthetic_training_data(n_samples: int = 6000, seed: int = 2026):
    """
    Generate realistic multi-regime DMA samples grounded in Data_Pack statistics.
    Features: [nf_z, al_z, nf_pct, inflow_pct, metered_pct, cusum_signal, has_billing_flag]
    Classes: 0=healthy, 1=physical_leak_onset, 2=billing_batch_artifact, 3=heat_demand_surge
    """
    rng = np.random.default_rng(seed)
    X_list, y_cls, y_nrw = [], [], []
    per_class = n_samples // 4

    for cls_idx in range(4):
        for _ in range(per_class):
            if cls_idx == 0:  # healthy
                nf_z = rng.normal(0.0, 0.7)
                al_z = rng.normal(0.0, 0.8)
                nf_pct = rng.normal(0.0, 2.0)
                inflow_pct = rng.normal(0.0, 2.2)
                metered_pct = inflow_pct + rng.normal(0.0, 0.8)
                cusum = float(rng.random() < 0.03)
                bill_flag = 0.0
                nrw = max(0.0, rng.normal(2.0, 1.5))
            elif cls_idx == 1:  # physical_leak_onset
                nf_z = rng.uniform(2.0, 9.5)
                al_z = rng.uniform(2.0, 9.0)
                nf_pct = rng.uniform(12.0, 62.0)
                metered_pct = rng.normal(1.5, 2.5)
                inflow_pct = metered_pct + rng.uniform(6.0, 35.0)
                cusum = float(rng.random() < 0.88)
                bill_flag = 0.0
                nrw = rng.uniform(25.0, 185.0)
            elif cls_idx == 2:  # billing_batch_artifact
                nf_z = rng.normal(0.1, 0.5)
                al_z = rng.uniform(-12.0, -2.5)
                nf_pct = rng.normal(0.5, 1.8)
                inflow_pct = rng.normal(0.5, 1.5)
                metered_pct = rng.uniform(22.0, 48.0)
                cusum = 0.0
                bill_flag = float(rng.random() < 0.92)
                nrw = 0.0
            else:  # heat_demand_surge
                nf_z = rng.normal(0.2, 0.6)
                al_z = rng.normal(0.1, 0.8)
                nf_pct = rng.normal(1.0, 2.0)
                surge = rng.uniform(7.0, 20.0)
                inflow_pct = surge + rng.normal(0.0, 1.0)
                metered_pct = surge + rng.normal(0.0, 1.0)
                cusum = 0.0
                bill_flag = 0.0
                nrw = max(0.0, rng.normal(3.0, 2.0))

            X_list.append([nf_z, al_z, nf_pct, inflow_pct, metered_pct, cusum, bill_flag])
            y_cls.append(cls_idx)
            y_nrw.append(nrw)

    X = np.array(X_list, dtype=np.float32)
    yc = np.array(y_cls, dtype=np.int64)
    yn = np.array(y_nrw, dtype=np.float32)
    perm = rng.permutation(len(X))
    return X[perm], yc[perm], yn[perm]


def train_pytorch_model_on_t4():
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[T4 Train] Using device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))

    X, yc, yn = generate_synthetic_training_data(6000)
    split = int(0.8 * len(X))
    X_train, X_val = X[:split], X[split:]
    yc_train, yc_val = yc[:split], yc[split:]
    yn_train, yn_val = yn[:split], yn[split:]

    mean = X_train.mean(axis=0)
    std = np.maximum(X_train.std(axis=0), 1e-6)
    X_train_n = (X_train - mean) / std
    X_val_n = (X_val - mean) / std

    class MultiTaskRiskNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc1 = nn.Linear(7, 32)
            self.fc2 = nn.Linear(32, 16)
            self.cls_head = nn.Linear(16, 4)
            self.nrw_head = nn.Linear(16, 1)

        def forward(self, x):
            h = torch.relu(self.fc1(x))
            h = torch.relu(self.fc2(h))
            return self.cls_head(h), self.nrw_head(h).squeeze(-1)

    model = MultiTaskRiskNet().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    ce_loss = nn.CrossEntropyLoss()
    huber_loss = nn.HuberLoss(delta=10.0)

    train_loader = DataLoader(
        TensorDataset(torch.tensor(X_train_n), torch.tensor(yc_train), torch.tensor(yn_train)),
        batch_size=128,
        shuffle=True,
    )

    t0 = time.perf_counter()
    for _ in range(35):
        model.train()
        for bx, byc, byn in train_loader:
            bx, byc, byn = bx.to(device), byc.to(device), byn.to(device)
            opt.zero_grad()
            logits, nrw_pred = model(bx)
            loss = ce_loss(logits, byc) + 0.02 * huber_loss(nrw_pred, byn)
            loss.backward()
            opt.step()

    train_sec = round(time.perf_counter() - t0, 3)

    model.eval()
    with torch.no_grad():
        vx = torch.tensor(X_val_n).to(device)
        v_logits, v_nrw = model(vx)
        preds = v_logits.argmax(dim=1).cpu().numpy()
        val_acc = float((preds == yc_val).mean())
        val_mae = float(np.abs(np.maximum(0.0, v_nrw.cpu().numpy()) - yn_val).mean())

    sd = {k: v.detach().cpu().numpy() for k, v in model.state_dict().items()}
    out_npz = ARTIFACTS_DIR / "t4_risk_model.npz"
    np.savez(
        out_npz,
        mean=mean.astype(np.float64),
        std=std.astype(np.float64),
        W1=sd["fc1.weight"].T.astype(np.float64),
        b1=sd["fc1.bias"].astype(np.float64),
        W2=sd["fc2.weight"].T.astype(np.float64),
        b2=sd["fc2.bias"].astype(np.float64),
        W_cls=sd["cls_head.weight"].T.astype(np.float64),
        b_cls=sd["cls_head.bias"].astype(np.float64),
        W_nrw=sd["nrw_head.weight"].T.astype(np.float64),
        b_nrw=sd["nrw_head.bias"].astype(np.float64),
    )
    print(f"[T4 Train] Saved {out_npz} | val_acc={val_acc:.4f} | val_nrw_mae={val_mae:.2f} kL/d | time={train_sec}s")
    return {
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "train_samples": len(X_train),
        "val_samples": len(X_val),
        "val_accuracy": round(val_acc, 4),
        "val_nrw_mae_kl_day": round(val_mae, 2),
        "train_seconds": train_sec,
        "artifact_path": str(out_npz.name),
    }


def benchmark_minilm_on_t4():
    try:
        import torch
        from sentence_transformers import SentenceTransformer
    except ImportError:
        return {"status": "skipped", "reason": "sentence-transformers not installed"}

    burst_csv = DATA_DIR / "scenarios" / "scenario_b_report_flood" / "citizen_reports_burst.csv"
    if not burst_csv.exists():
        return {"status": "skipped", "reason": "burst csv missing"}

    with burst_csv.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    texts = [r["text"] for r in rows]

    device = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.perf_counter()
    model = SentenceTransformer("sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2", device=device)
    emb = model.encode(texts, normalize_embeddings=True)
    sim = emb @ emb.T
    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    cross_script_sim = round(float(sim[0, 2]), 4)
    print(f"[T4 NLP] MiniLM BN<->EN similarity = {cross_script_sim} in {elapsed_ms} ms")
    return {
        "status": "completed",
        "device": device,
        "model": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
        "num_reports": len(texts),
        "bn_en_duplicate_similarity": cross_script_sim,
        "elapsed_ms": elapsed_ms,
    }


def main():
    try:
        train_metrics = train_pytorch_model_on_t4()
    except ImportError:
        print("PyTorch not installed in this environment. Install requirements-kaggle-t4.txt on Kaggle T4.")
        sys.exit(1)

    nlp_metrics = benchmark_minilm_on_t4()
    report = {"t4_training": train_metrics, "minilm_benchmark": nlp_metrics}
    report_path = ARTIFACTS_DIR / "t4_training_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"[Done] Report written to {report_path}")


if __name__ == "__main__":
    main()
