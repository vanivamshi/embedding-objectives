"""Command-line entry point.

    python -m emb data      # verify the SciFact files are present
    python -m emb eval      # train everything + evaluate -> results/results.json
    python -m emb report    # format results -> results/SUMMARY.md (+ charts)
    python -m emb all       # eval then report
"""
from __future__ import annotations

import sys

from .config import DATA


def _check_data() -> bool:
    need = ["corpus.jsonl", "queries.jsonl", "qrels/train.tsv", "qrels/test.tsv"]
    missing = [f for f in need if not (DATA / f).exists()]
    if missing:
        print(f"[data] MISSING under {DATA}: {missing}")
        print("Download BEIR SciFact, e.g.:")
        print("  curl -sL -o data/scifact.zip "
              "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip")
        print("  (cd data && python -c \"import zipfile;zipfile.ZipFile('scifact.zip').extractall('.')\")")
        return False
    print(f"[data] ok: {DATA}")
    return True


def main(argv=None) -> int:
    args = list(argv if argv is not None else sys.argv[1:])
    cmd = args[0] if args else "all"

    if cmd == "data":
        return 0 if _check_data() else 1
    if cmd in ("eval", "all"):
        if not _check_data():
            return 1
        from .eval import run as run_eval
        run_eval()
        if cmd == "all":
            from .report import run as run_report
            run_report()
        return 0
    if cmd == "report":
        from .report import run as run_report
        run_report()
        return 0

    print(__doc__)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
