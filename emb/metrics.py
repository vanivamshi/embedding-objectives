"""Ranking metrics computed directly from qrels (no sklearn / pytrec_eval).

A `ranking` is a list of document ids ordered best-first. `qrels` maps a query id
to {doc_id: relevance}. Relevance is binary for SciFact but graded is supported.
All metrics are averaged over the queries that have at least one judged positive.
"""
from __future__ import annotations

import math


def _dcg(rels: list[float]) -> float:
    return sum(r / math.log2(i + 2) for i, r in enumerate(rels))


def ndcg_at_k(ranking: list[str], rel: dict[str, int], k: int) -> float:
    gains = [float(rel.get(d, 0)) for d in ranking[:k]]
    dcg = _dcg(gains)
    ideal = sorted((float(v) for v in rel.values()), reverse=True)[:k]
    idcg = _dcg(ideal)
    return dcg / idcg if idcg > 0 else 0.0


def recall_at_k(ranking: list[str], rel: dict[str, int], k: int) -> float:
    total = sum(1 for v in rel.values() if v > 0)
    if total == 0:
        return 0.0
    hit = sum(1 for d in ranking[:k] if rel.get(d, 0) > 0)
    return hit / total


def mrr_at_k(ranking: list[str], rel: dict[str, int], k: int) -> float:
    for i, d in enumerate(ranking[:k]):
        if rel.get(d, 0) > 0:
            return 1.0 / (i + 1)
    return 0.0


def evaluate(rankings: dict[str, list[str]], qrels: dict[str, dict[str, int]],
             k_values=(10, 100), ndcg_k: int = 10, mrr_k: int = 10) -> dict[str, float]:
    """Mean metrics over all queries present in qrels."""
    qids = [q for q in qrels if qrels[q]]
    n = len(qids)
    out = {f"ndcg@{ndcg_k}": 0.0, f"mrr@{mrr_k}": 0.0}
    for k in k_values:
        out[f"recall@{k}"] = 0.0
    for q in qids:
        r = rankings.get(q, [])
        out[f"ndcg@{ndcg_k}"] += ndcg_at_k(r, qrels[q], ndcg_k)
        out[f"mrr@{mrr_k}"] += mrr_at_k(r, qrels[q], mrr_k)
        for k in k_values:
            out[f"recall@{k}"] += recall_at_k(r, qrels[q], k)
    if n:
        for key in out:
            out[key] /= n
    out["n_queries"] = n
    return out
