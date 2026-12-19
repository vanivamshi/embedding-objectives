"""Load the BEIR SciFact collection and turn it into training-ready tensors.

The on-disk format (BEIR standard) is:
  corpus.jsonl   : {"_id", "title", "text", ...}  one JSON object per line
  queries.jsonl  : {"_id", "text", ...}
  qrels/train.tsv, qrels/test.tsv : query-id <TAB> corpus-id <TAB> score

We build a single shared word vocabulary from the corpus + queries, encode every
text to a padded id sequence, and expose:
  * a Corpus object (ids, lengths, raw token lists for BM25),
  * query sets (train / dev / test) with their qrels,
where `dev` is carved out of the official train split so hybrid weights and early
stopping never touch the test queries.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .config import HP, HP_DEFAULT

PAD, UNK = 0, 1
_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    """Lowercase word tokenizer; keeps alphanumeric tokens of length >= 2."""
    return [t for t in _TOKEN_RE.findall(text.lower()) if len(t) >= 2]


# --------------------------------------------------------------------------- #
# raw readers
# --------------------------------------------------------------------------- #
def _read_jsonl(path: Path) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _read_qrels(path: Path) -> dict[str, dict[str, int]]:
    qrels: dict[str, dict[str, int]] = {}
    with open(path, encoding="utf-8") as fh:
        header = fh.readline()  # query-id corpus-id score
        assert "query-id" in header, f"unexpected qrels header: {header!r}"
        for line in fh:
            parts = line.split()
            if len(parts) < 3:
                continue
            qid, did, score = parts[0], parts[1], int(parts[2])
            if score > 0:
                qrels.setdefault(qid, {})[did] = score
    return qrels


# --------------------------------------------------------------------------- #
# vocabulary
# --------------------------------------------------------------------------- #
@dataclass
class Vocab:
    stoi: dict[str, int]
    itos: list[str]
    df: np.ndarray  # document frequency per id (for idf / BM25)

    def __len__(self) -> int:
        return len(self.itos)

    def encode(self, tokens: list[str]) -> list[int]:
        s = self.stoi
        return [s.get(t, UNK) for t in tokens]


def build_vocab(token_docs: list[list[str]], hp: HP) -> Vocab:
    df_counter: dict[str, int] = {}
    for toks in token_docs:
        for t in set(toks):
            df_counter[t] = df_counter.get(t, 0) + 1
    # keep terms with df >= min_df, most frequent first, capped at max_vocab
    kept = [(t, d) for t, d in df_counter.items() if d >= hp.min_df]
    kept.sort(key=lambda x: (-x[1], x[0]))
    kept = kept[: hp.max_vocab]
    itos = ["<pad>", "<unk>"] + [t for t, _ in kept]
    stoi = {t: i for i, t in enumerate(itos)}
    df = np.zeros(len(itos), dtype=np.float64)
    for t, d in kept:
        df[stoi[t]] = d
    return Vocab(stoi=stoi, itos=itos, df=df)


# --------------------------------------------------------------------------- #
# encoded collections
# --------------------------------------------------------------------------- #
@dataclass
class Encoded:
    ids: list[str]                 # external ids, aligned with rows
    token_ids: list[list[int]]     # vocab ids (truncated), no padding
    tokens: list[list[str]]        # raw tokens (truncated) for BM25/tfidf
    index: dict[str, int]          # external id -> row


def _encode_texts(ids, texts, vocab: Vocab, hp: HP) -> Encoded:
    token_ids, tokens = [], []
    for txt in texts:
        toks = tokenize(txt)[: hp.max_len]
        tokens.append(toks)
        token_ids.append(vocab.encode(toks))
    index = {i: r for r, i in enumerate(ids)}
    return Encoded(ids=list(ids), token_ids=token_ids, tokens=tokens, index=index)


@dataclass
class Dataset:
    vocab: Vocab
    corpus: Encoded
    queries: Encoded                       # all queries (train+test), by id
    qrels_train: dict[str, dict[str, int]]
    qrels_dev: dict[str, dict[str, int]]
    qrels_test: dict[str, dict[str, int]]
    hp: HP

    # convenience: training pairs (query_id, pos_doc_id)
    def train_pairs(self) -> list[tuple[str, str]]:
        pairs = []
        for qid, rels in self.qrels_train.items():
            for did in rels:
                pairs.append((qid, did))
        return pairs


def load(data_dir: Path | None = None, hp: HP = HP_DEFAULT, verbose: bool = True) -> Dataset:
    from .config import DATA

    d = Path(data_dir or DATA)
    corpus_rows = _read_jsonl(d / "corpus.jsonl")
    query_rows = _read_jsonl(d / "queries.jsonl")
    qrels_train_all = _read_qrels(d / "qrels" / "train.tsv")
    qrels_test = _read_qrels(d / "qrels" / "test.tsv")

    corpus_ids = [r["_id"] for r in corpus_rows]
    corpus_texts = [((r.get("title") or "") + " " + (r.get("text") or "")).strip()
                    for r in corpus_rows]
    query_ids = [r["_id"] for r in query_rows]
    query_texts = [r.get("text") or "" for r in query_rows]

    # vocabulary from corpus + queries
    corpus_tokens = [tokenize(t)[: hp.max_len] for t in corpus_texts]
    query_tokens = [tokenize(t)[: hp.max_len] for t in query_texts]
    vocab = build_vocab(corpus_tokens + query_tokens, hp)

    corpus = _encode_texts(corpus_ids, corpus_texts, vocab, hp)
    queries = _encode_texts(query_ids, query_texts, vocab, hp)

    # carve a dev split out of TRAIN queries (deterministic)
    train_qids = sorted(qrels_train_all.keys(), key=lambda x: int(x))
    rng = np.random.RandomState(0)
    perm = rng.permutation(len(train_qids))
    n_dev = max(1, int(round(hp.dev_frac * len(train_qids))))
    dev_ids = {train_qids[i] for i in perm[:n_dev]}
    qrels_dev = {q: qrels_train_all[q] for q in train_qids if q in dev_ids}
    qrels_train = {q: qrels_train_all[q] for q in train_qids if q not in dev_ids}

    if verbose:
        print(f"[data] corpus={len(corpus_ids)} vocab={len(vocab)} "
              f"train_q={len(qrels_train)} dev_q={len(qrels_dev)} test_q={len(qrels_test)}")
    return Dataset(vocab, corpus, queries, qrels_train, qrels_dev, qrels_test, hp)
