"""Fast unit tests — no dataset download required."""
import numpy as np
import torch

from emb import losses, metrics, retrieval
from emb.config import HP
from emb.data import Encoded, build_vocab, tokenize
from emb.models import DenseEncoder, SparseEncoder, pad_batch


def test_tokenize():
    assert tokenize("Hello, WORLD! a b2 x") == ["hello", "world", "b2"]


def test_build_vocab_min_df():
    docs = [["a", "b"], ["a", "c"], ["a", "b"]]
    v = build_vocab(docs, HP(min_df=2))
    assert "a" in v.stoi and "b" in v.stoi
    assert "c" not in v.stoi            # df=1 dropped
    assert v.itos[0] == "<pad>" and v.itos[1] == "<unk>"
    assert v.df[v.stoi["a"]] == 3


def test_metrics_known_values():
    # ranking puts the one relevant doc at position 2 (rank 2)
    ranking = ["x", "rel", "y", "z"]
    rel = {"rel": 1}
    assert abs(metrics.mrr_at_k(ranking, rel, 10) - 0.5) < 1e-9
    assert abs(metrics.recall_at_k(ranking, rel, 10) - 1.0) < 1e-9
    assert abs(metrics.recall_at_k(ranking, rel, 1) - 0.0) < 1e-9
    # ndcg: gain 1 at rank2 -> 1/log2(3); ideal 1/log2(2)=1
    assert abs(metrics.ndcg_at_k(ranking, rel, 10) - (1 / np.log2(3))) < 1e-9


def test_dense_encoder_normalised():
    torch.manual_seed(0)
    enc = DenseEncoder(vocab_size=50, dim=16)
    ids, mask = pad_batch([[2, 3, 4], [5, 0, 0], []], device=torch.device("cpu"))
    out = enc(ids, mask)
    assert out.shape == (3, 16)
    norms = out.norm(dim=-1).detach().numpy()
    assert np.allclose(norms, 1.0, atol=1e-5)


def test_info_nce_decreases_with_aligned_pairs():
    torch.manual_seed(0)
    q = torch.nn.functional.normalize(torch.randn(8, 16), dim=-1)
    aligned = losses.info_nce(q, q.clone(), temperature=0.05)      # perfect match
    shuffled = losses.info_nce(q, q[torch.randperm(8)], 0.05)
    assert aligned < shuffled


def test_triplet_nonneg():
    q = torch.nn.functional.normalize(torch.randn(6, 16), dim=-1)
    d = torch.nn.functional.normalize(torch.randn(6, 16), dim=-1)
    assert losses.triplet(q, d, margin=0.2) >= 0.0


def test_flops_zero_when_empty():
    assert float(losses.flops(torch.zeros(4, 10))) == 0.0


def _toy_vocab():
    docs = [["cat", "sat", "mat"], ["dog", "ran", "park"], ["cat", "dog", "pet"]]
    return build_vocab(docs * 2, HP(min_df=1)), docs


def test_sparse_rep_is_sparse_and_weighted():
    vocab, docs = _toy_vocab()
    enc = SparseEncoder(vocab, n_docs=6)
    tok = [vocab.encode(d) for d in docs]
    rep = enc.rep(tok, device=torch.device("cpu"))
    assert rep.shape == (3, len(vocab))
    # each doc activates at most its distinct tokens
    for i, d in enumerate(docs):
        assert (rep[i] > 0).sum().item() <= len(set(d))
    idx, val = enc.encode_sparse(tok, device=torch.device("cpu"))
    assert all(len(idx[i]) <= len(set(d)) for i, d in enumerate(docs))


def test_hybrid_and_rank():
    a = np.array([[0.0, 1.0, 0.6]])
    b = np.array([[1.0, 0.0, 0.6]])
    fused = retrieval.hybrid_score_matrix(a, b, alpha=0.5)
    # after min-max fusion: d0,d1 -> 0.5 each, d2 -> 0.6, so d2 wins
    r = retrieval.rank(fused, ["q"], ["d0", "d1", "d2"], topk=3)
    assert r["q"][0] == "d2"
