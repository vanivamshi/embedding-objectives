# embedding-objectives

**Training objectives for text embeddings, from scratch, on CPU.** This repo trains
dense, sparse, and hybrid retrieval representations on the
[BEIR / SciFact](https://github.com/beir-cellar/beir) scientific-claim verification
benchmark and compares them against strong lexical baselines (BM25, TF-IDF) with
standard IR metrics (nDCG@10, Recall@10/100, MRR@10).

Nothing here calls a pretrained encoder. The token embeddings, the projection head,
and the learned per-term sparse weights are all randomly (or idf-) initialised and
trained with **contrastive learning** (InfoNCE, in-batch negatives) and
**metric learning** (triplet loss). The point is to show the *training objective*,
not to download a model that already works.

```
pip install -e .
python -m emb all          # downloads nothing if data/ is present; trains + evaluates
```

---

## Why this exists

A dense bi-encoder, a learned-sparse (SPLADE-style) encoder, and a BM25/dense hybrid
are the three representation families used in modern retrieval. This project
implements and *trains* all three on the same data with the same objective so the
trade-offs are visible:

- **Dense** — generalises semantically but, trained from scratch on a few hundred
  pairs, is weaker alone than a well-tuned lexical model.
- **Sparse (learned lexical)** — keeps exact-match precision and interpretability
  while learning term importances beyond idf.
- **Hybrid** — fuses the two; the complementary errors of lexical and semantic
  matching make the fused ranker beat either component.

## Results

Dataset: **SciFact** — 5,183 abstracts, 809 train (split 688 train / 121 dev) /
300 test claims, binary relevance. Everything trained from scratch on CPU in
**~173 s**. Numbers below are a real run (`results/SUMMARY.md`); reproduce with
`python -m emb all`.

| System | nDCG@10 | MRR@10 | Recall@10 | Recall@100 |
|---|---|---|---|---|
| BM25 | 0.6463 | 0.6109 | 0.7707 | 0.8752 |
| TF-IDF | 0.6269 | 0.5853 | 0.7768 | 0.8842 |
| Sparse-init (idf, untrained) | 0.6240 | 0.5855 | 0.7642 | 0.8836 |
| Sparse (learned) | 0.6279 | 0.5909 | 0.7682 | 0.8809 |
| Dense (Triplet) | 0.6187 | 0.6007 | 0.6818 | 0.7863 |
| Dense (InfoNCE) | 0.6069 | 0.5905 | 0.6740 | 0.7767 |
| Hybrid (Dense+Sparse) | 0.7459 | 0.7218 | 0.8411 | **0.9143** |
| **Hybrid (Dense+BM25)** | **0.7571** | **0.7311** | **0.8520** | 0.9127 |

Headline findings:

- **Hybrid wins by complementarity.** Fusing the from-scratch dense encoder with
  BM25 reaches **0.757 nDCG@10 / 0.852 Recall@10 — +0.111 nDCG (+17%)** over BM25
  alone (0.646), with the fusion weight `alpha=0.7` tuned on dev. Dense+Sparse fuses
  almost as well (0.746) and gives the best Recall@100 (0.914).
- **Dense alone is honestly weaker here.** With ~690 training pairs and no
  pretraining, the dense bi-encoder lands at 0.61 nDCG@10 — below BM25, as expected
  on a lexical benchmark like SciFact. Its value is as the *complementary* signal in
  the hybrid, not as a standalone retriever.
- **Learned-sparse stays sparse.** The FLOPS-regularised lexical encoder keeps only
  **110 of 18,550 vocab dims active per document (0.59% dense)**, matching TF-IDF
  while remaining fully interpretable; contrastive training nudges it above its idf
  warm-start (+0.004 nDCG@10).

---

## How it works

### Data (`emb/data.py`)
BEIR's JSONL/TSV format is read into a shared word vocabulary (lowercased
alphanumeric tokens, `min_df=2`, capped at 30k). Each text becomes a padded id
sequence. A **dev split** is carved out of the official *train* queries so hybrid
fusion weights and early stopping never see a test query.

| field | shape | meaning |
|---|---|---|
| `corpus.token_ids` | list[list[int]] | vocab ids per document |
| `qrels_train/dev/test` | qid → {docid: rel} | relevance judgements |
| `train_pairs()` | list[(qid, docid)] | positive pairs for contrastive training |

### Dense encoder (`emb/models.py::DenseEncoder`)
`Embedding → masked mean-pool → residual projection + LayerNorm → L2-normalise`.
Queries and documents share weights (a bi-encoder) and are compared by cosine
similarity. Trained with:

- **InfoNCE** (`losses.info_nce`): in-batch negatives, symmetric cross-entropy,
  temperature `0.05`. Every other document in the batch is a negative.
- **Triplet** (`losses.triplet`): hardest in-batch negative, cosine-distance margin.

### Learned-sparse encoder (`emb/models.py::SparseEncoder`)
Each vocabulary term has a learnable weight `g_t = softplus(w_t)`; a text maps to a
high-dimensional, mostly-zero vector `rep[t] = g_t · log(1 + tf_t)`. Documents are
scored by dot product. A **FLOPS regulariser** (`losses.flops`) keeps the
representation sparse (only a few hundred of ~18k dims active per document). Weights
are **warm-started from idf and then reshaped by the contrastive objective** — the
reported "training delta" is the gain over that idf start.

### Hybrid (`emb/retrieval.py`)
Per-query min-max normalisation of two score vectors, then `alpha·A + (1-alpha)·B`.
`alpha` is tuned on the **dev** split only, then applied to test.

### Baselines (`emb/baselines.py`)
BM25 (Lucene idf, `k1=0.9, b=0.4`) and TF-IDF cosine (`ltc`), built on a shared
numpy inverted index — no sklearn.

### Metrics (`emb/metrics.py`)
`nDCG@10`, `Recall@10`, `Recall@100`, `MRR@10`, computed directly from qrels and
averaged over queries. All systems rank the full corpus.

---

## Reproduce

Requirements: Python ≥ 3.10, `torch` and `numpy` (CPU is fine; `matplotlib` optional
for charts). ~15k vocab, trains in a few minutes on a laptop.

```bash
python -m venv --system-site-packages .venv && . .venv/bin/activate
pip install -e .

# 1. get the data (one small zip, ~3 MB)
mkdir -p data && curl -sL -o data/scifact.zip \
  https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip
(cd data && python -c "import zipfile;zipfile.ZipFile('scifact.zip').extractall('.')")

python -m emb data      # verify files are in place
python -m emb all       # train dense + sparse, tune hybrid, evaluate, write report
```

Outputs land in `results/`:

| file | contents |
|---|---|
| `results.json` | every metric, training history, hybrid alphas, sparsity stats |
| `SUMMARY.md` | the formatted results table |
| `ndcg.png`, `training.png` | bar chart + contrastive training curves (if matplotlib) |

### What a run prints
```
[data] corpus=5183 vocab=18550 train_q=... dev_q=... test_q=300
[dense:infonce] ep00 loss=... dev_ndcg@10=...
[sparse]        ep00 loss=... dev_ndcg@10=...
[eval] wrote results/results.json  (...s)
```

### Configuration
All knobs live in `emb/config.py` (`HP` dataclass): `dim`, `temperature`,
`triplet_margin`, `flops_lambda`, epochs, learning rates, `dev_frac`. Paths honour
`EMB_ROOT` / `EMB_DATA` / `EMB_RESULTS`; set `EMB_SEED` for a different seed.

---

## Project layout
```
emb/
  config.py      paths, seed, device, HP dataclass
  data.py        BEIR loader, tokenizer, vocabulary, train/dev split
  models.py      DenseEncoder, SparseEncoder (+ batching)
  losses.py      info_nce, triplet, flops
  metrics.py     ndcg@k, recall@k, mrr@k from qrels
  baselines.py   BM25 + TF-IDF over a numpy inverted index
  retrieval.py   score matrices, hybrid fusion, ranking
  train.py       contrastive training loops with dev early-stopping
  eval.py        orchestration -> results/results.json
  report.py      results/SUMMARY.md + charts
tests/test_emb.py   unit tests (no download needed)
```

## Design choices & honesty notes
- **From scratch, so lexical is a tough baseline.** With only a few hundred training
  pairs and no pretraining, the dense model is *not* expected to beat BM25 alone on
  SciFact (a notoriously lexical benchmark). The interesting, reproducible result is
  that the hybrid beats BM25 — i.e. the learned semantic signal is *complementary*.
- **No test leakage.** Hybrid `alpha` and early stopping use a dev split taken from
  train queries; test queries are touched only at final evaluation.
- **Sparse is stored sparse.** The learned-sparse corpus is kept as (indices, values)
  and scored with a sparse mat-mul; reported density is the real active-dimension
  count, not an artefact.
- **Deterministic.** Fixed seeds; `use_deterministic_algorithms(warn_only=True)`.

## Extensions
- Warm-start dense token embeddings from GloVe/fastText (still "training an embedding
  model", much stronger absolute numbers).
- Hard-negative mining (BM25 negatives) instead of in-batch only.
- Swap the mean-pool encoder for a small 2-layer Transformer.
- Add more BEIR datasets (NFCorpus, FiQA) via the same loader.
