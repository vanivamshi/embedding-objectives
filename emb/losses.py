"""Training objectives for the embedding models.

info_nce   - contrastive learning with in-batch negatives (the SimCLR / DPR
             objective). Every other document in the batch is a negative for a
             given query. Symmetric: query->doc and doc->query.
triplet    - metric-learning objective: pull the positive closer than a sampled
             negative by at least `margin` (cosine distance).
flops      - sparsity regulariser for the learned-sparse model; penalises the
             squared expected activation per dimension so few terms stay active.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def info_nce(q: torch.Tensor, d: torch.Tensor, temperature: float) -> torch.Tensor:
    """q, d: (B, dim) L2-normalised. Positives are on the diagonal."""
    logits = (q @ d.t()) / temperature            # (B, B)
    target = torch.arange(q.size(0), device=q.device)
    return 0.5 * (F.cross_entropy(logits, target) + F.cross_entropy(logits.t(), target))


def triplet(q: torch.Tensor, d: torch.Tensor, margin: float) -> torch.Tensor:
    """Hardest-in-batch negative triplet loss on cosine distance."""
    sim = q @ d.t()                               # (B, B), diagonal = positives
    pos = sim.diagonal()
    neg_mask = torch.eye(q.size(0), device=q.device, dtype=torch.bool)
    sim_neg = sim.masked_fill(neg_mask, float("-inf"))
    hardest_neg = sim_neg.max(dim=1).values       # highest-scoring wrong doc
    return F.relu(margin - pos + hardest_neg).mean()


def flops(rep: torch.Tensor) -> torch.Tensor:
    """FLOPS sparsity regulariser (Paria et al.). rep: (B, V) >= 0."""
    return (rep.mean(dim=0) ** 2).sum()
