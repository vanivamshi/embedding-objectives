"""Run the full comparison and write results/results.json.

Pipeline:
  1. load SciFact, build the lexical inverted index (BM25 / TF-IDF)
  2. train dense (InfoNCE), dense (Triplet), and the learned-sparse encoder
  3. tune hybrid fusion weight alpha on the DEV split only
  4. evaluate every system on the held-out TEST queries (rank all 5,183 docs)
  5. record the sparse model's sparsity and the train-vs-init delta

All numbers are produced here; report.py only formats what this writes.
"""
from __future__ import annotations

import json
import time

import numpy as np

from . import metrics, retrieval
from .baselines import InvertedIndex
from .config import HP_DEFAULT, K_VALUES, MRR_K, NDCG_K, RESULTS, seed_everything, setup_torch
from .data import Dataset, load
from .models import SparseEncoder
from .train import train_dense, train_sparse

ALPHAS = np.round(np.linspace(0.0, 1.0, 11), 2)


def _test_metrics(score_matrix, qids, ds: Dataset) -> dict:
    rankings = retrieval.rank(score_matrix, qids, ds.corpus.ids, topk=max(K_VALUES))
    return metrics.evaluate(rankings, ds.qrels_test, K_VALUES, NDCG_K, MRR_K)


def _tune_alpha(a_dev, b_dev, dev_qids, ds: Dataset):
    best_a, best_v = 0.5, -1.0
    for al in ALPHAS:
        fused = retrieval.hybrid_score_matrix(a_dev, b_dev, float(al))
        r = retrieval.rank(fused, dev_qids, ds.corpus.ids, topk=100)
        v = metrics.evaluate(r, ds.qrels_dev, ndcg_k=NDCG_K)[f"ndcg@{NDCG_K}"]
        if v > best_v:
            best_v, best_a = v, float(al)
    return best_a, best_v


def run(hp=HP_DEFAULT, verbose: bool = True) -> dict:
    t0 = time.time()
    seed_everything()
    device = setup_torch()
    ds = load(hp=hp, verbose=verbose)

    index = InvertedIndex(ds.corpus, len(ds.vocab))
    test_q = list(ds.qrels_test.keys())
    dev_q = list(ds.qrels_dev.keys())

    results = {"systems": {}, "meta": {}, "hybrid": {}, "sparsity": {}, "training": {}}

    # ---- lexical baselines ------------------------------------------------ #
    bm25_test = retrieval.bm25_score_matrix(index, ds, test_q)
    tfidf_test = retrieval.tfidf_score_matrix(index, ds, test_q)
    results["systems"]["BM25"] = _test_metrics(bm25_test, test_q, ds)
    results["systems"]["TF-IDF"] = _test_metrics(tfidf_test, test_q, ds)

    # ---- sparse: measure UNTRAINED (idf warm-start) baseline first -------- #
    sparse_init = SparseEncoder(ds.vocab, n_docs=len(ds.corpus.token_ids)).to(device)
    init_test = retrieval.sparse_score_matrix(sparse_init, ds, test_q, device)
    results["systems"]["Sparse-init (idf, untrained)"] = _test_metrics(init_test, test_q, ds)

    # ---- train encoders --------------------------------------------------- #
    dense_nce, h_nce = train_dense(ds, hp, device, objective="infonce", verbose=verbose)
    dense_tri, h_tri = train_dense(ds, hp, device, objective="triplet", verbose=verbose)
    sparse, h_sp = train_sparse(ds, hp, device, verbose=verbose)
    results["training"] = {"dense_infonce": h_nce, "dense_triplet": h_tri, "sparse": h_sp}

    dense_nce_test = retrieval.dense_score_matrix(dense_nce, ds, test_q, device)
    dense_tri_test = retrieval.dense_score_matrix(dense_tri, ds, test_q, device)
    sparse_test = retrieval.sparse_score_matrix(sparse, ds, test_q, device)
    results["systems"]["Dense (InfoNCE)"] = _test_metrics(dense_nce_test, test_q, ds)
    results["systems"]["Dense (Triplet)"] = _test_metrics(dense_tri_test, test_q, ds)
    results["systems"]["Sparse (learned)"] = _test_metrics(sparse_test, test_q, ds)

    # pick best dense objective by DEV
    best_dense_name = max(
        ["dense_infonce", "dense_triplet"],
        key=lambda k: results["training"][k]["best_dev_ndcg@10"],
    )
    dense_best_test = dense_nce_test if best_dense_name == "dense_infonce" else dense_tri_test
    dense_best_model = dense_nce if best_dense_name == "dense_infonce" else dense_tri

    # ---- hybrids (alpha tuned on dev) ------------------------------------- #
    dense_dev = retrieval.dense_score_matrix(dense_best_model, ds, dev_q, device)
    bm25_dev = retrieval.bm25_score_matrix(index, ds, dev_q)
    sparse_dev = retrieval.sparse_score_matrix(sparse, ds, dev_q, device)

    for name, b_dev, b_test in [
        ("Hybrid (Dense+BM25)", bm25_dev, bm25_test),
        ("Hybrid (Dense+Sparse)", sparse_dev, sparse_test),
    ]:
        alpha, dev_v = _tune_alpha(dense_dev, b_dev, dev_q, ds)
        fused = retrieval.hybrid_score_matrix(dense_best_test, b_test, alpha)
        results["systems"][name] = _test_metrics(fused, test_q, ds)
        results["hybrid"][name] = {"alpha_dense": alpha, "dev_ndcg@10": dev_v}

    # ---- sparsity stats --------------------------------------------------- #
    cidx, _ = sparse.encode_sparse(ds.corpus.token_ids, device)
    active = np.array([len(x) for x in cidx], dtype=np.float64)
    results["sparsity"] = {
        "avg_active_dims": float(active.mean()),
        "vocab_size": int(len(ds.vocab)),
        "density_pct": float(100.0 * active.mean() / len(ds.vocab)),
    }

    results["meta"] = {
        "dataset": "BEIR/SciFact",
        "n_corpus": len(ds.corpus.ids),
        "n_train_q": len(ds.qrels_train),
        "n_dev_q": len(ds.qrels_dev),
        "n_test_q": len(ds.qrels_test),
        "best_dense_objective": best_dense_name,
        "seconds": round(time.time() - t0, 1),
        "k_values": list(K_VALUES),
    }

    out = RESULTS / "results.json"
    out.write_text(json.dumps(results, indent=2))
    if verbose:
        print(f"\n[eval] wrote {out}  ({results['meta']['seconds']}s)")
    return results
