"""Hybrid retrieval (BM25 + dense RRF) and lightweight ONNX cross-encoder reranking.

Designed to stay within Render's 512 MB free-tier RAM budget:
  * BM25Okapi is implemented in pure Python with zero extra dependencies.
  * Reranking uses fastembed's quantised ONNX TextCrossEncoder
    (`Xenova/ms-marco-MiniLM-L-6-v2`, ~23 MB) instead of PyTorch.
"""
from __future__ import annotations

import logging
import math
import re
from collections import Counter
from functools import lru_cache
from typing import Any

logger = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokenization preserving IDs like 'sev1' or 'v2'."""
    return _TOKEN_RE.findall((text or "").lower())


def bm25_rank(
    query: str,
    candidates: list[dict[str, Any]],
    *,
    top_k: int = 16,
    k1: float = 1.5,
    b: float = 0.75,
) -> list[dict[str, Any]]:
    """Rank candidate chunks with Okapi BM25 over `content` + `file_name`."""
    query_tokens = tokenize(query)
    if not query_tokens or not candidates:
        return []

    doc_tokens: list[list[str]] = [
        tokenize(f"{item.get('file_name', '')} {item.get('content', '')}")
        for item in candidates
    ]
    n_docs = len(doc_tokens)
    avgdl = sum(len(tokens) for tokens in doc_tokens) / max(n_docs, 1)
    if avgdl == 0:
        return []

    # Document frequency for query terms only.
    unique_query_terms = set(query_tokens)
    df: Counter[str] = Counter()
    for tokens in doc_tokens:
        present = unique_query_terms.intersection(tokens)
        for term in present:
            df[term] += 1

    scored: list[tuple[float, dict[str, Any]]] = []
    for item, tokens in zip(candidates, doc_tokens, strict=False):
        if not tokens:
            continue
        tf = Counter(tokens)
        dl = len(tokens)
        score = 0.0
        for term in query_tokens:
            freq = tf.get(term, 0)
            if freq == 0:
                continue
            n_q = df.get(term, 0)
            idf = math.log((n_docs - n_q + 0.5) / (n_q + 0.5) + 1.0)
            denom = freq + k1 * (1.0 - b + b * (dl / avgdl))
            score += idf * ((freq * (k1 + 1.0)) / denom)
        if score > 0.0:
            enriched = dict(item)
            enriched["bm25_score"] = round(score, 6)
            enriched["score"] = round(score, 6)
            scored.append((score, enriched))

    scored.sort(key=lambda pair: pair[0], reverse=True)
    return [item for _, item in scored[:top_k]]


def _chunk_key(item: dict[str, Any]) -> tuple[int, str]:
    return (int(item.get("document_id", 0) or 0), str(item.get("content", "")))


def reciprocal_rank_fusion(
    dense_results: list[dict[str, Any]],
    lexical_results: list[dict[str, Any]],
    *,
    k_rrf: int = 60,
    dense_weight: float = 0.5,
    lexical_weight: float = 0.5,
    top_k: int = 16,
) -> list[dict[str, Any]]:
    """Combine dense and lexical rankings using weighted Reciprocal Rank Fusion."""
    fused_scores: dict[tuple[int, str], float] = {}
    items_by_key: dict[tuple[int, str], dict[str, Any]] = {}

    for rank, item in enumerate(dense_results, start=1):
        key = _chunk_key(item)
        fused_scores[key] = fused_scores.get(key, 0.0) + dense_weight / (k_rrf + rank)
        items_by_key.setdefault(key, dict(item))

    for rank, item in enumerate(lexical_results, start=1):
        key = _chunk_key(item)
        fused_scores[key] = fused_scores.get(key, 0.0) + lexical_weight / (k_rrf + rank)
        items_by_key.setdefault(key, dict(item))

    ordered_keys = sorted(fused_scores, key=lambda key: fused_scores[key], reverse=True)
    results: list[dict[str, Any]] = []
    for key in ordered_keys[:top_k]:
        entry = dict(items_by_key[key])
        entry["rrf_score"] = round(fused_scores[key], 6)
        entry["score"] = round(fused_scores[key], 6)
        results.append(entry)
    return results


class OnnxReranker:
    """Thin wrapper around fastembed's ONNX TextCrossEncoder."""

    def __init__(self, model_name: str = "Xenova/ms-marco-MiniLM-L-6-v2") -> None:
        from fastembed.rerank.cross_encoder import TextCrossEncoder

        self.model_name = model_name
        self._encoder = TextCrossEncoder(model_name=model_name)

    def rerank(
        self,
        query: str,
        candidates: list[dict[str, Any]],
        *,
        top_k: int = 4,
    ) -> list[dict[str, Any]]:
        if not candidates:
            return []
        if len(candidates) == 1:
            return candidates[:top_k]

        documents = [str(item.get("content", "")) for item in candidates]
        scores = list(self._encoder.rerank(query, documents))
        paired = sorted(
            zip(scores, candidates, strict=False),
            key=lambda pair: float(pair[0]),
            reverse=True,
        )
        reranked: list[dict[str, Any]] = []
        for score, item in paired[:top_k]:
            enriched = dict(item)
            enriched["rerank_score"] = round(float(score), 6)
            enriched["score"] = round(float(score), 6)
            reranked.append(enriched)
        return reranked


@lru_cache(maxsize=2)
def get_reranker(model_name: str = "Xenova/ms-marco-MiniLM-L-6-v2") -> OnnxReranker:
    """Load the ONNX cross-encoder once per process."""
    return OnnxReranker(model_name=model_name)


def rerank_candidates(
    query: str,
    candidates: list[dict[str, Any]],
    *,
    top_k: int = 4,
    model_name: str = "Xenova/ms-marco-MiniLM-L-6-v2",
) -> list[dict[str, Any]]:
    """Rerank candidates with graceful fallback to existing order if ONNX fails."""
    if not candidates or len(candidates) <= 1:
        return candidates[:top_k]
    try:
        reranker = get_reranker(model_name)
        return reranker.rerank(query, candidates, top_k=top_k)
    except Exception as exc:
        logger.warning("Reranker '%s' unavailable (%s); using pre-rerank order", model_name, exc)
        return candidates[:top_k]
