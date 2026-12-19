"""Format results/results.json into results/SUMMARY.md (+ optional PNG charts)."""
from __future__ import annotations

import json

from .config import K_VALUES, MRR_K, NDCG_K, RESULTS

ORDER = [
    "BM25", "TF-IDF", "Sparse-init (idf, untrained)", "Sparse (learned)",
    "Dense (Triplet)", "Dense (InfoNCE)",
    "Hybrid (Dense+Sparse)", "Hybrid (Dense+BM25)",
]


def _cols():
    cols = [f"ndcg@{NDCG_K}", f"mrr@{MRR_K}"] + [f"recall@{k}" for k in K_VALUES]
    return cols


def to_markdown(results: dict) -> str:
    cols = _cols()
    sysres = results["systems"]
    names = [n for n in ORDER if n in sysres] + [n for n in sysres if n not in ORDER]
    best = {c: max(sysres[n].get(c, 0) for n in names) for c in cols}

    lines = ["# SciFact retrieval — from-scratch embedding objectives\n"]
    m = results["meta"]
    lines.append(
        f"Dataset **{m['dataset']}**: {m['n_corpus']} docs, "
        f"{m['n_train_q']} train / {m['n_dev_q']} dev / {m['n_test_q']} test queries. "
        f"Trained from scratch on CPU in {m['seconds']}s. "
        f"Best dense objective (by dev): **{m['best_dense_objective']}**.\n"
    )
    header = "| System | " + " | ".join(cols) + " |"
    sep = "|" + "---|" * (len(cols) + 1)
    lines += [header, sep]
    for n in names:
        row = [n]
        for c in cols:
            v = sysres[n].get(c, 0.0)
            cell = f"{v:.4f}"
            if abs(v - best[c]) < 1e-9:
                cell = f"**{cell}**"
            row.append(cell)
        lines.append("| " + " | ".join(row) + " |")

    sp = results["sparsity"]
    lines.append(
        f"\n**Learned-sparse model:** {sp['avg_active_dims']:.0f} active dims / doc "
        f"out of {sp['vocab_size']} vocab ({sp['density_pct']:.2f}% dense).\n"
    )
    for name, info in results.get("hybrid", {}).items():
        lines.append(f"- {name}: alpha(dense)={info['alpha_dense']} "
                     f"(tuned on dev, dev ndcg@10={info['dev_ndcg@10']:.4f})")

    # train vs init delta for the sparse story
    if "Sparse-init (idf, untrained)" in sysres and "Sparse (learned)" in sysres:
        a = sysres["Sparse-init (idf, untrained)"][f"ndcg@{NDCG_K}"]
        b = sysres["Sparse (learned)"][f"ndcg@{NDCG_K}"]
        lines.append(f"\n**Training delta (sparse):** idf warm-start ndcg@{NDCG_K} "
                     f"{a:.4f} -> trained {b:.4f} ({b - a:+.4f}).")
    return "\n".join(lines) + "\n"


def _charts(results: dict) -> list[str]:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return []
    made = []

    # 1) ndcg@10 bar chart
    sysres = results["systems"]
    names = [n for n in ORDER if n in sysres]
    vals = [sysres[n][f"ndcg@{NDCG_K}"] for n in names]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.barh(range(len(names)), vals, color="#4C78A8")
    ax.set_yticks(range(len(names)), names)
    ax.invert_yaxis()
    ax.set_xlabel(f"nDCG@{NDCG_K} (SciFact test)")
    ax.set_title("From-scratch retrievers on SciFact")
    for i, v in enumerate(vals):
        ax.text(v + 0.003, i, f"{v:.3f}", va="center", fontsize=8)
    fig.tight_layout()
    p = RESULTS / "ndcg.png"
    fig.savefig(p, dpi=120)
    plt.close(fig)
    made.append(str(p))

    # 2) training curves (dev ndcg@10)
    tr = results.get("training", {})
    fig, ax = plt.subplots(figsize=(8, 4.2))
    for key, label in [("dense_infonce", "Dense InfoNCE"),
                       ("dense_triplet", "Dense Triplet"), ("sparse", "Sparse")]:
        h = tr.get(key, {}).get("history", [])
        if h:
            ax.plot([e["epoch"] for e in h], [e["dev_ndcg@10"] for e in h], label=label)
    ax.set_xlabel("epoch")
    ax.set_ylabel(f"dev nDCG@{NDCG_K}")
    ax.set_title("Contrastive training curves")
    ax.legend()
    fig.tight_layout()
    p = RESULTS / "training.png"
    fig.savefig(p, dpi=120)
    plt.close(fig)
    made.append(str(p))
    return made


def run(verbose: bool = True) -> str:
    results = json.loads((RESULTS / "results.json").read_text())
    md = to_markdown(results)
    (RESULTS / "SUMMARY.md").write_text(md)
    charts = _charts(results)
    if verbose:
        print(md)
        if charts:
            print("charts:", ", ".join(charts))
    return md
