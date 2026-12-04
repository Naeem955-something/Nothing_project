"""Intelligence Role 3: Citizen Report NLP (CPU TF-IDF Primary + Optional T4 MiniLM)."""

import re
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from app.config import ENABLE_MINILM
from app.ingest import parse_utc_ts


CONCEPT_PATTERNS: List[Tuple[str, str]] = [
    (r"(পানি\s*নেই|পানি\s*আসে\s*না|no\s*water|line\s*dry|pani\s*nei|water\s*shortage)", " concept_no_water "),
    (r"(পানির\s*চাপ\s*(খুব\s*)?কম|চাপ\s*(একদম\s*)?কম|low\s*pressure|pani\s*kom|trickle)", " concept_low_pressure "),
    (r"(ধানমন্ডি\s*২৭|ধানমন্ডি\s*27|dhanmondi\s*27|dhanmondi)", " loc_dhanmondi_27 "),
    (r"(বেড়িবাঁধ|বেড়িবাধ|beribadh|beri\s*bandh|beribandh|মোহাম্মদপুর|mohammadpur)", " loc_beribadh "),
    (r"(মিরপুর\s*১০|মিরপুর-১০|mirpur\s*10|mirpur-10)", " loc_mirpur_10 "),
    (r"(মিরপুর\s*১২|মিরপুর-১২|পল্লবী|mirpur\s*12|pallabi)", " loc_mirpur_12 "),
    (r"(জলাবদ্ধতা|waterlogging)", " flag_ambiguous_flood "),
]


def normalize_report_text(text: str, landmark: Optional[str] = None) -> str:
    combined = f"{text or ''} {landmark or ''}".strip().lower()
    extras = []
    for pattern, token in CONCEPT_PATTERNS:
        if re.search(pattern, combined, flags=re.IGNORECASE):
            extras.append(token)
    cleaned = re.sub(r"[^\w\s\u0980-\u09FF-]", " ", combined)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return (cleaned + " " + " ".join(extras)).strip()


class CitizenNLPEngine:
    def __init__(self):
        self._minilm_model = None
        self._minilm_attempted = False

    def _get_minilm(self):
        if not ENABLE_MINILM:
            return None
        if self._minilm_attempted:
            return self._minilm_model
        self._minilm_attempted = True
        try:
            from sentence_transformers import SentenceTransformer
            import torch

            device = "cuda" if torch.cuda.is_available() else "cpu"
            self._minilm_model = SentenceTransformer(
                "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
                device=device,
            )
        except Exception:
            self._minilm_model = None
        return self._minilm_model

    def compute_similarity_matrix(self, texts: List[str]) -> Tuple[np.ndarray, str]:
        if len(texts) <= 1:
            return np.ones((len(texts), len(texts)), dtype=float), "cpu_tfidf_char_wb"

        model = self._get_minilm()
        if model is not None:
            try:
                emb = model.encode(texts, normalize_embeddings=True)
                sim = np.clip(emb @ emb.T, 0.0, 1.0)
                return sim, "t4_minilm"
            except Exception:
                pass

        vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=1)
        mat = vec.fit_transform(texts)
        sim = cosine_similarity(mat)
        return sim, "cpu_tfidf_char_wb"


_NLP_ENGINE = CitizenNLPEngine()


def run_citizen_role(
    dmas: List[Dict[str, Any]],
    reports: List[Dict[str, Any]],
    eval_clock: str,
    citizen_nlp_down: bool = False,
) -> Dict[str, Any]:
    """
    Cluster and deduplicate citizen reports per DMA within 60-min windows.
    Handles citizen_nlp_down resilience toggle cleanly.
    """
    per_dma: Dict[str, Dict[str, Any]] = {}
    if citizen_nlp_down:
        for d in dmas:
            per_dma[d["dma_id"]] = {
                "status": "unavailable",
                "citizen_score": 0.0,
                "raw_report_count": 0,
                "unique_cluster_count": 0,
                "duplicate_count": 0,
                "burst_detected": False,
                "needs_geo_review_count": 0,
                "nlp_mode": "unavailable",
                "evidence": ["Citizen NLP intelligence role is currently unavailable (resilience degraded mode)"],
            }
        return {"per_dma": per_dma, "unresolved_reports": [], "nlp_mode": "unavailable"}

    eval_dt = parse_utc_ts(eval_clock)
    unresolved = [r for r in reports if not r.get("resolved_dma_id") or r.get("needs_geo_review") == 1]

    by_dma: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in reports:
        if r.get("resolved_dma_id"):
            by_dma[r["resolved_dma_id"]].append(r)

    active_nlp_mode = "cpu_tfidf_char_wb"

    for d in dmas:
        dma_id = d["dma_id"]
        dma_reports = sorted(by_dma.get(dma_id, []), key=lambda x: x["ts"])

        recent = []
        for r in dma_reports:
            dt = parse_utc_ts(r["ts"])
            if (eval_dt - dt).total_seconds() <= 7 * 86400:
                recent.append(r)

        raw_count = len(recent)
        if raw_count == 0:
            per_dma[dma_id] = {
                "status": "active",
                "citizen_score": 0.0,
                "raw_report_count": 0,
                "unique_cluster_count": 0,
                "duplicate_count": 0,
                "burst_detected": False,
                "needs_geo_review_count": 0,
                "nlp_mode": active_nlp_mode,
                "evidence": ["No recent citizen complaints linked to this DMA"],
            }
            continue

        norm_texts = [normalize_report_text(r["text"], r.get("landmark")) for r in recent]
        sim_mat, mode_used = _NLP_ENGINE.compute_similarity_matrix(norm_texts)
        active_nlp_mode = mode_used

        id_to_idx = {r["report_id"]: idx for idx, r in enumerate(recent)}
        parent = list(range(raw_count))

        def find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(a: int, b: int) -> None:
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[rb] = ra

        times = [parse_utc_ts(r["ts"]) for r in recent]
        for i in range(raw_count):
            dup_target = recent[i].get("duplicate_of")
            if dup_target and dup_target in id_to_idx:
                union(i, id_to_idx[dup_target])
            for j in range(i + 1, raw_count):
                time_diff_min = abs((times[j] - times[i]).total_seconds()) / 60.0
                if time_diff_min <= 60.0 and sim_mat[i, j] >= 0.42:
                    union(i, j)

        clusters = defaultdict(list)
        for i in range(raw_count):
            clusters[find(i)].append(recent[i])

        unique_clusters = len(clusters)
        duplicate_count = raw_count - unique_clusters
        ambiguous_text_count = sum(1 for nt in norm_texts if "flag_ambiguous_flood" in nt)

        reports_6h = sum(1 for t in times if 0.0 <= (eval_dt - t).total_seconds() <= 6 * 3600)
        burst_detected = reports_6h >= 4 or raw_count >= 5

        citizen_score = min(
            1.0,
            0.22 * min(unique_clusters, 3)
            + (0.28 if burst_detected else 0.0)
            + 0.04 * min(duplicate_count, 5),
        )

        evidence = [
            f"{raw_count} citizen reports ({reports_6h} in last 6h) collapsed into {unique_clusters} unique cluster(s) ({duplicate_count} duplicate(s) removed via {mode_used})"
        ]
        if burst_detected:
            evidence.append("Report burst detected — requires deduplication & cross-check against SCADA")
        if ambiguous_text_count > 0:
            evidence.append(f"{ambiguous_text_count} report(s) contain ambiguous wording (e.g., waterlogging vs no water)")

        per_dma[dma_id] = {
            "status": "active",
            "citizen_score": round(citizen_score, 3),
            "raw_report_count": raw_count,
            "reports_6h": reports_6h,
            "unique_cluster_count": unique_clusters,
            "duplicate_count": duplicate_count,
            "burst_detected": burst_detected,
            "needs_geo_review_count": sum(1 for r in recent if r.get("needs_geo_review") == 1),
            "nlp_mode": mode_used,
            "evidence": evidence,
        }

    return {
        "per_dma": per_dma,
        "unresolved_reports": [
            {
                "report_id": r["report_id"],
                "text": r["text"],
                "landmark": r.get("landmark"),
                "reason": r.get("resolution_method", "unresolved"),
            }
            for r in unresolved
        ],
        "nlp_mode": active_nlp_mode,
    }
