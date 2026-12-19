"""From-scratch embedding models, trained on CPU.

DenseEncoder
    A learned token-embedding table, masked mean-pooling, and a small projection
    head producing an L2-normalised dense vector. Trained with a contrastive /
    metric-learning objective (see losses.py). This is a bi-encoder: queries and
    documents share weights and are compared by cosine similarity.

SparseEncoder
    A *learned lexical* representation in the spirit of SPLADE: every vocabulary
    term has a learnable importance weight g_t = softplus(w_t). A text maps to a
    high-dimensional, mostly-zero vector  rep[t] = g_t * log(1 + tf_t)  over the
    vocabulary. Terms are scored by dot product. A FLOPS regulariser pushes most
    weights toward zero so the representation stays genuinely sparse. Weights are
    warm-started from idf and then *reshaped by the contrastive objective* — the
    whole point is to show training moves them off the idf prior.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .data import PAD, Vocab


# --------------------------------------------------------------------------- #
# batching helpers
# --------------------------------------------------------------------------- #
def pad_batch(token_id_lists: list[list[int]], device) -> tuple[torch.Tensor, torch.Tensor]:
    """Pad a list of id sequences to (B, Lmax); return (ids, mask)."""
    maxlen = max((len(x) for x in token_id_lists), default=1)
    maxlen = max(maxlen, 1)
    B = len(token_id_lists)
    ids = torch.full((B, maxlen), PAD, dtype=torch.long)
    mask = torch.zeros((B, maxlen), dtype=torch.float32)
    for i, seq in enumerate(token_id_lists):
        if seq:
            ids[i, : len(seq)] = torch.tensor(seq, dtype=torch.long)
            mask[i, : len(seq)] = 1.0
    return ids.to(device), mask.to(device)


# --------------------------------------------------------------------------- #
# dense bi-encoder
# --------------------------------------------------------------------------- #
class DenseEncoder(nn.Module):
    def __init__(self, vocab_size: int, dim: int = 256):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, dim, padding_idx=PAD)
        self.proj = nn.Linear(dim, dim)
        self.norm = nn.LayerNorm(dim)
        nn.init.normal_(self.emb.weight, std=0.02)
        with torch.no_grad():
            self.emb.weight[PAD].zero_()

    def forward(self, ids: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        e = self.emb(ids)                                  # (B, L, d)
        denom = mask.sum(1, keepdim=True).clamp_min(1.0)
        pooled = (e * mask.unsqueeze(-1)).sum(1) / denom   # masked mean
        h = self.norm(pooled + F.gelu(self.proj(pooled)))  # residual projection
        return F.normalize(h, dim=-1)                       # unit sphere

    @torch.no_grad()
    def encode(self, token_id_lists: list[list[int]], device, batch_size: int = 256) -> np.ndarray:
        self.eval()
        out = []
        for i in range(0, len(token_id_lists), batch_size):
            ids, mask = pad_batch(token_id_lists[i : i + batch_size], device)
            out.append(self(ids, mask).cpu().numpy())
        return np.concatenate(out, 0) if out else np.zeros((0, self.emb.embedding_dim), np.float32)


# --------------------------------------------------------------------------- #
# learned sparse (lexical) encoder
# --------------------------------------------------------------------------- #
class SparseEncoder(nn.Module):
    def __init__(self, vocab: Vocab, n_docs: int):
        super().__init__()
        self.V = len(vocab)
        idf = np.log((n_docs + 1.0) / (vocab.df + 1.0)) + 1.0   # smoothed idf
        idf[:2] = 0.0                                            # pad/unk off
        # warm-start g_t = softplus(w_t) ~= idf  => w_t = inverse_softplus(idf)
        idf_t = torch.tensor(np.clip(idf, 1e-4, None), dtype=torch.float32)
        w0 = torch.log(torch.expm1(idf_t).clamp_min(1e-6))
        self.w = nn.Parameter(w0)

    def weights(self) -> torch.Tensor:
        g = F.softplus(self.w)
        g = g.clone()
        g[PAD] = 0.0
        return g

    def rep(self, token_id_lists: list[list[int]], device) -> torch.Tensor:
        """Dense (B, V) representation; mostly zero. Used during training."""
        B = len(token_id_lists)
        rep = torch.zeros((B, self.V), dtype=torch.float32, device=device)
        for i, seq in enumerate(token_id_lists):
            if not seq:
                continue
            idx = torch.tensor(seq, dtype=torch.long, device=device)
            tf = torch.zeros(self.V, dtype=torch.float32, device=device)
            tf.scatter_add_(0, idx, torch.ones_like(idx, dtype=torch.float32))
            rep[i] = torch.log1p(tf)
        return rep * self.weights().unsqueeze(0)

    @torch.no_grad()
    def encode_sparse(self, token_id_lists: list[list[int]], device, eps: float = 1e-6):
        """Return per-text (indices, values) arrays — the sparse representation."""
        self.eval()
        g = self.weights().cpu().numpy()
        out_idx, out_val = [], []
        for seq in token_id_lists:
            if not seq:
                out_idx.append(np.zeros(0, np.int64))
                out_val.append(np.zeros(0, np.float32))
                continue
            u, c = np.unique(np.asarray(seq, dtype=np.int64), return_counts=True)
            v = np.log1p(c.astype(np.float32)) * g[u]
            keep = v > eps
            out_idx.append(u[keep])
            out_val.append(v[keep].astype(np.float32))
        return out_idx, out_val
