"""Exploratory data analysis: label frequencies, cardinality, co-occurrence, text length.

Usage::

    python -m emotion_detection.eda
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from emotion_detection import plots
from emotion_detection.config import DATA_PATH, FIGURES_DIR, LABELS, RESULTS_DIR
from emotion_detection.data import label_matrix, load_dataset


def dataset_stats(df: pd.DataFrame) -> dict:
    y = label_matrix(df)
    per_row = y.sum(axis=1)
    words = df["text"].str.split().str.len()
    co = y.T @ y
    np.fill_diagonal(co, 0)
    return {
        "n_texts": int(len(df)),
        "label_counts": {lab: int(c) for lab, c in zip(LABELS, y.sum(axis=0), strict=True)},
        "label_share": {lab: round(float(c), 4) for lab, c in
                        zip(LABELS, y.mean(axis=0), strict=True)},
        "label_cardinality": round(float(per_row.mean()), 3),
        "labels_per_text": {int(k): int(v) for k, v in
                            pd.Series(per_row).value_counts().sort_index().items()},
        "co_occurrence": {a: {b: int(co[i, j]) for j, b in enumerate(LABELS)}
                          for i, a in enumerate(LABELS)},
        "words_per_text": {k: round(float(v), 2) for k, v in words.describe().items()},
        "mean_words_by_label": {lab: round(float(words[df[lab] == 1].mean()), 2)
                                for lab in LABELS},
        "exact_duplicate_texts": int(df["text"].duplicated().sum()),
    }


def make_figures(df: pd.DataFrame, stats: dict, out: Path) -> None:
    plots.hbar(stats["label_counts"], "How often each emotion is present",
               f"texts labelled with the emotion (n = {stats['n_texts']:,})",
               out / "label_distribution.png")
    plots.hbar({f"{k} label{'s' if k != 1 else ''}": v
                for k, v in stats["labels_per_text"].items()},
               "Number of emotions per text", "texts", out / "labels_per_text.png")
    co = np.array([[stats["co_occurrence"][a][b] for b in LABELS] for a in LABELS])
    plots.heatmap(co, LABELS, "Emotion co-occurrence (texts with both)",
                  out / "label_cooccurrence.png")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", type=Path, default=DATA_PATH)
    ap.add_argument("--figures", type=Path, default=FIGURES_DIR)
    ap.add_argument("--results", type=Path, default=RESULTS_DIR)
    args = ap.parse_args(argv)

    df = load_dataset(args.data)
    stats = dataset_stats(df)
    args.results.mkdir(parents=True, exist_ok=True)
    (args.results / "dataset_stats.json").write_text(json.dumps(stats, indent=2))
    make_figures(df, stats, args.figures)
    print(json.dumps({k: stats[k] for k in ("n_texts", "label_counts", "label_cardinality")},
                     indent=2))


if __name__ == "__main__":
    main()
