"""Central configuration: paths, seed, device, and hyper-parameters.

Everything downstream imports from here so a run is reproducible and the knobs
live in one place. Paths can be overridden with environment variables so the
same code runs in CI, a container, or a laptop without edits.
"""
from __future__ import annotations

import os
import random
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

# --- paths -----------------------------------------------------------------
ROOT = Path(os.environ.get("EMB_ROOT", Path(__file__).resolve().parent.parent))
DATA = Path(os.environ.get("EMB_DATA", ROOT / "data" / "scifact"))
RESULTS = Path(os.environ.get("EMB_RESULTS", ROOT / "results"))
RESULTS.mkdir(parents=True, exist_ok=True)

# --- determinism -----------------------------------------------------------
SEED = int(os.environ.get("EMB_SEED", "0"))


def seed_everything(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    import torch

    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


# --- compute ---------------------------------------------------------------
def setup_torch():
    import torch

    # This project is designed to train from scratch on CPU in minutes.
    n = max(1, min(8, (os.cpu_count() or 4)))
    torch.set_num_threads(n)
    return torch.device("cpu")


# Metric cutoffs reported everywhere.
K_VALUES = (10, 100)
MRR_K = 10
NDCG_K = 10


@dataclass
class HP:
    """Hyper-parameters for the from-scratch encoders."""

    # vocabulary
    min_df: int = 2          # drop terms occurring in < min_df docs
    max_vocab: int = 30000   # cap vocabulary (most frequent kept)
    max_len: int = 256       # truncate documents to this many tokens

    # dense encoder
    dim: int = 256           # embedding / projection dimension
    dense_epochs: int = 50
    dense_lr: float = 2e-3
    temperature: float = 0.05
    triplet_margin: float = 0.2

    # sparse (learned lexical) encoder
    sparse_epochs: int = 40
    sparse_lr: float = 5e-3
    flops_lambda: float = 3e-4   # sparsity regularizer strength

    # optimisation shared
    batch_size: int = 64
    weight_decay: float = 1e-4
    grad_clip: float = 5.0

    # data split
    dev_frac: float = 0.15   # fraction of TRAIN queries held out for dev

    extra: dict = field(default_factory=dict)


HP_DEFAULT = HP()
