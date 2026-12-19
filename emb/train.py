"""Training loops for the dense and sparse encoders.

Both train on (query, positive-document) pairs from the SciFact train split using
in-batch negatives. Dev nDCG@10 (on queries held out of training) drives early
stopping, and the best-on-dev weights are returned. No test query is ever touched
during training or model selection.
"""
from __future__ import annotations

import copy

import numpy as np
import torch
import torch.nn.functional as F

from . import losses, metrics, retrieval
from .config import HP, NDCG_K
from .data import Dataset
from .models import DenseEncoder, SparseEncoder


def _batches(pairs, batch_size, rng):
    order = rng.permutation(len(pairs))
    for i in range(0, len(pairs), batch_size):
        yield [pairs[j] for j in order[i : i + batch_size]]


def _doc_tokens(ds: Dataset, dids):
    return [ds.corpus.token_ids[ds.corpus.index[d]] for d in dids]


def _dev_ndcg(score_matrix, qids, ds) -> float:
    rankings = retrieval.rank(score_matrix, qids, ds.corpus.ids, topk=100)
    return metrics.evaluate(rankings, ds.qrels_dev, ndcg_k=NDCG_K)[f"ndcg@{NDCG_K}"]


# --------------------------------------------------------------------------- #
def train_dense(ds: Dataset, hp: HP, device, objective: str = "infonce",
                verbose: bool = True) -> tuple[DenseEncoder, dict]:
    from .models import pad_batch

    model = DenseEncoder(len(ds.vocab), hp.dim).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=hp.dense_lr, weight_decay=hp.weight_decay)
    pairs = ds.train_pairs()
    rng = np.random.RandomState(0)
    dev_qids = list(ds.qrels_dev.keys())

    history, best_dev, best_state = [], -1.0, None
    for ep in range(hp.dense_epochs):
        model.train()
        tot = 0.0
        for batch in _batches(pairs, hp.batch_size, rng):
            qids = [q for q, _ in batch]
            dids = [d for _, d in batch]
            qi, qm = pad_batch(retrieval.query_token_ids(ds, qids), device)
            di, dm = pad_batch(_doc_tokens(ds, dids), device)
            q = model(qi, qm)
            d = model(di, dm)
            if objective == "triplet":
                loss = losses.triplet(q, d, hp.triplet_margin)
            else:
                loss = losses.info_nce(q, d, hp.temperature)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), hp.grad_clip)
            opt.step()
            tot += float(loss.detach())
        sm = retrieval.dense_score_matrix(model, ds, dev_qids, device)
        dev = _dev_ndcg(sm, dev_qids, ds)
        history.append({"epoch": ep, "loss": tot, "dev_ndcg@10": dev})
        if dev > best_dev:
            best_dev, best_state = dev, copy.deepcopy(model.state_dict())
        if verbose and (ep % 5 == 0 or ep == hp.dense_epochs - 1):
            print(f"[dense:{objective}] ep{ep:02d} loss={tot:6.3f} dev_ndcg@10={dev:.4f}")
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, {"history": history, "best_dev_ndcg@10": best_dev, "objective": objective}


def train_sparse(ds: Dataset, hp: HP, device, verbose: bool = True) -> tuple[SparseEncoder, dict]:
    model = SparseEncoder(ds.vocab, n_docs=len(ds.corpus.token_ids)).to(device)
    logit_scale = torch.nn.Parameter(torch.tensor(0.0, device=device))  # CLIP-style temp
    opt = torch.optim.AdamW(
        list(model.parameters()) + [logit_scale], lr=hp.sparse_lr, weight_decay=0.0
    )
    pairs = ds.train_pairs()
    rng = np.random.RandomState(0)
    dev_qids = list(ds.qrels_dev.keys())

    history, best_dev, best_state = [], -1.0, None
    for ep in range(hp.sparse_epochs):
        model.train()
        tot = 0.0
        for batch in _batches(pairs, hp.batch_size, rng):
            qids = [q for q, _ in batch]
            dids = [d for _, d in batch]
            qr = model.rep(retrieval.query_token_ids(ds, qids), device)   # (B,V)
            dr = model.rep(_doc_tokens(ds, dids), device)                 # (B,V)
            logits = (qr @ dr.t()) * torch.exp(logit_scale).clamp(max=100.0)
            target = torch.arange(len(batch), device=device)
            loss = 0.5 * (F.cross_entropy(logits, target) + F.cross_entropy(logits.t(), target))
            loss = loss + hp.flops_lambda * losses.flops(torch.cat([qr, dr], 0))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(model.parameters()) + [logit_scale], hp.grad_clip)
            opt.step()
            tot += float(loss.detach())
        sm = retrieval.sparse_score_matrix(model, ds, dev_qids, device)
        dev = _dev_ndcg(sm, dev_qids, ds)
        history.append({"epoch": ep, "loss": tot, "dev_ndcg@10": dev})
        if dev > best_dev:
            best_dev, best_state = dev, copy.deepcopy(model.state_dict())
        if verbose and (ep % 5 == 0 or ep == hp.sparse_epochs - 1):
            print(f"[sparse] ep{ep:02d} loss={tot:6.3f} dev_ndcg@10={dev:.4f}")
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, {"history": history, "best_dev_ndcg@10": best_dev}
