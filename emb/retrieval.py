"""Turn models / baselines into per-query score matrices and ranked lists.

Every retriever exposes the same shape: a dense score matrix (n_queries, n_docs)
aligned to the corpus order, so ranking, fusion, and metric computation are shared.
Hybrid retrieval = per-query min-max normalisation of two score matrices followed
by a convex combination  alpha*A + (1-alpha)*B.
"""
from __future__ import annotations

import numpy as np
import torch

from .baselines import InvertedIndex
from .data import Dataset
from .models import DenseEncoder, SparseEncoder


def query_token_ids(ds: Dataset, qids: list[str]) -> list[list[int]]:
    return [ds.queries.token_ids[ds.queries.index[q]] for q in qids]


# --------------------------------------------------------------------------- #
# score matrices  (n_queries, n_docs)
# --------------------------------------------------------------------------- #
def dense_score_matrix(model: DenseEncoder, ds: Dataset, qids: list[str], device) -> np.ndarray:
    doc_mat = model.encode(ds.corpus.token_ids, device)             # (N, d)
    q_mat = model.encode(query_token_ids(ds, qids), device)         # (nq, d)
    return q_mat @ doc_mat.T


def sparse_score_matrix(model: SparseEncoder, ds: Dataset, qids: list[str], device) -> np.ndarray:
    idx, val = model.encode_sparse(ds.corpus.token_ids, device)     # corpus sparse
    N, V = len(ds.corpus.token_ids), model.V
    rows = np.concatenate([np.full(len(idx[d]), d) for d in range(N) if len(idx[d])]) \
        if any(len(x) for x in idx) else np.zeros(0, np.int64)
    cols = np.concatenate([idx[d] for d in range(N) if len(idx[d])]) \
        if rows.size else np.zeros(0, np.int64)
    vals = np.concatenate([val[d] for d in range(N) if len(val[d])]) \
        if rows.size else np.zeros(0, np.float32)
    corpus_sp = torch.sparse_coo_tensor(
        np.stack([rows, cols]), torch.tensor(vals, dtype=torch.float32), size=(N, V)
    ).coalesce()

    qtok = query_token_ids(ds, qids)
    with torch.no_grad():
        q_dense = model.rep(qtok, device)                           # (nq, V) dense-ish
        scores = torch.sparse.mm(corpus_sp, q_dense.t()).to_dense().t()  # (nq, N)
    return scores.cpu().numpy()


def bm25_score_matrix(index: InvertedIndex, ds: Dataset, qids: list[str]) -> np.ndarray:
    qtok = query_token_ids(ds, qids)
    return np.stack([index.bm25_scores(q) for q in qtok])


def tfidf_score_matrix(index: InvertedIndex, ds: Dataset, qids: list[str]) -> np.ndarray:
    qtok = query_token_ids(ds, qids)
    return np.stack([index.tfidf_scores(q) for q in qtok])


# --------------------------------------------------------------------------- #
# fusion + ranking
# --------------------------------------------------------------------------- #
def _minmax_rows(m: np.ndarray) -> np.ndarray:
    lo = m.min(axis=1, keepdims=True)
    hi = m.max(axis=1, keepdims=True)
    return (m - lo) / np.maximum(hi - lo, 1e-12)


def hybrid_score_matrix(a: np.ndarray, b: np.ndarray, alpha: float) -> np.ndarray:
    return alpha * _minmax_rows(a) + (1.0 - alpha) * _minmax_rows(b)


def rank(score_matrix: np.ndarray, qids: list[str], corpus_ids: list[str],
         topk: int = 100) -> dict[str, list[str]]:
    rankings: dict[str, list[str]] = {}
    k = min(topk, score_matrix.shape[1])
    for i, q in enumerate(qids):
        row = score_matrix[i]
        top = np.argpartition(-row, k - 1)[:k]
        top = top[np.argsort(-row[top])]
        rankings[q] = [corpus_ids[j] for j in top]
    return rankings
