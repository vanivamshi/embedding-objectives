"""Unsupervised lexical baselines: BM25 and TF-IDF cosine.

Both are built on a shared inverted index over the corpus token-ids and return a
score vector over all documents for a given query, so retrieval.py can rank them
the same way it ranks the trained encoders. Implemented in numpy (no sklearn) to
keep the dependency surface at torch + numpy.
"""
from __future__ import annotations

import numpy as np

from .data import Encoded


class InvertedIndex:
    def __init__(self, corpus: Encoded, vocab_size: int, k1: float = 0.9, b: float = 0.4):
        self.N = len(corpus.token_ids)
        self.k1, self.b = k1, b
        self.V = vocab_size

        # postings: term -> (doc_ids, tf); doc length; df
        postings: dict[int, dict[int, int]] = {}
        dl = np.zeros(self.N, dtype=np.float32)
        for d, seq in enumerate(corpus.token_ids):
            if not seq:
                continue
            arr = np.asarray(seq, dtype=np.int64)
            u, c = np.unique(arr, return_counts=True)
            dl[d] = len(seq)
            for t, cnt in zip(u.tolist(), c.tolist()):
                postings.setdefault(t, {})[d] = cnt
        self.dl = dl
        self.avgdl = float(dl[dl > 0].mean()) if (dl > 0).any() else 1.0

        self.df = np.zeros(self.V, dtype=np.float64)
        self.post_docs: dict[int, np.ndarray] = {}
        self.post_tf: dict[int, np.ndarray] = {}
        for t, dd in postings.items():
            docs = np.fromiter(dd.keys(), dtype=np.int64, count=len(dd))
            tfs = np.fromiter(dd.values(), dtype=np.float32, count=len(dd))
            order = np.argsort(docs)
            self.post_docs[t] = docs[order]
            self.post_tf[t] = tfs[order]
            self.df[t] = len(dd)

        # BM25 idf (Lucene/Robertson form, >= 0)
        self.bm25_idf = np.log(1.0 + (self.N - self.df + 0.5) / (self.df + 0.5))
        # TF-IDF idf (smoothed, for ltc cosine)
        self.tfidf_idf = np.log((self.N + 1.0) / (self.df + 1.0)) + 1.0

        # precompute document L2 norms for tf-idf cosine
        norms = np.zeros(self.N, dtype=np.float64)
        for t in self.post_docs:
            w = (1.0 + np.log(self.post_tf[t])) * self.tfidf_idf[t]
            np.add.at(norms, self.post_docs[t], w * w)
        self.doc_norm = np.sqrt(np.maximum(norms, 1e-12))

    # ---- scoring ---------------------------------------------------------- #
    def bm25_scores(self, q_token_ids: list[int]) -> np.ndarray:
        scores = np.zeros(self.N, dtype=np.float64)
        if not q_token_ids:
            return scores
        qu = np.unique(np.asarray(q_token_ids, dtype=np.int64))
        denom_len = self.k1 * (1.0 - self.b + self.b * self.dl / self.avgdl)
        for t in qu.tolist():
            docs = self.post_docs.get(t)
            if docs is None:
                continue
            tf = self.post_tf[t]
            contrib = self.bm25_idf[t] * (tf * (self.k1 + 1.0)) / (tf + denom_len[docs])
            scores[docs] += contrib
        return scores

    def tfidf_scores(self, q_token_ids: list[int]) -> np.ndarray:
        scores = np.zeros(self.N, dtype=np.float64)
        if not q_token_ids:
            return scores
        u, c = np.unique(np.asarray(q_token_ids, dtype=np.int64), return_counts=True)
        qw = (1.0 + np.log(c.astype(np.float64))) * self.tfidf_idf[u]
        qnorm = np.sqrt(float((qw * qw).sum())) or 1.0
        for t, w in zip(u.tolist(), qw.tolist()):
            docs = self.post_docs.get(t)
            if docs is None:
                continue
            dw = (1.0 + np.log(self.post_tf[t])) * self.tfidf_idf[t]
            scores[docs] += w * dw
        return scores / (qnorm * self.doc_norm)
