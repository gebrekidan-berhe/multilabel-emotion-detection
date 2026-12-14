"""Predict emotions for new text with a trained model.

Usage::

    python -m emotion_detection.predict --text "I can't believe they cancelled it."
    python -m emotion_detection.predict --input new.csv --output predictions.csv
    python -m emotion_detection.predict --model mlp --text "..."   # TF-IDF neural network

Run ``python -m emotion_detection.train`` first to create ``artifacts/``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from emotion_detection.config import ARTIFACTS_DIR, LABELS
from emotion_detection.data import load_dataset


def load_model(kind: str = "logreg", artifacts: Path = ARTIFACTS_DIR):
    if kind == "logreg":
        path = artifacts / "tfidf_logreg.joblib"
        if not path.exists():
            sys.exit(f"{path} not found - run `python -m emotion_detection.train` first.")
        return joblib.load(path)
    path = artifacts / "tfidf_mlp"
    if not path.exists():
        sys.exit(f"{path} not found - run `python -m emotion_detection.train` first.")
    from emotion_detection.models.neural import TfidfMLPClassifier

    return TfidfMLPClassifier.load(path)


def predict(file_path: str | Path, model=None) -> np.ndarray:
    """Course API: CSV in the training format -> (n_texts, 5) array of 0/1 predictions."""
    model = model or load_model()
    df = load_dataset(file_path, require_labels=False)
    return np.asarray(model.predict(df["text"].tolist()), dtype=int)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Predict emotions for text.")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--text", nargs="+", help="one or more texts")
    src.add_argument("--input", type=Path, help="CSV with a 'text' column")
    ap.add_argument("--output", type=Path, help="where to write the CSV predictions")
    ap.add_argument("--model", choices=["logreg", "mlp"], default="logreg",
                    help="logreg: recommended, no TensorFlow needed; mlp: TF-IDF neural network")
    ap.add_argument("--artifacts", type=Path, default=ARTIFACTS_DIR)
    args = ap.parse_args(argv)

    model = load_model(args.model, args.artifacts)
    if args.text:
        preds = np.asarray(model.predict(args.text), dtype=int)
        for text, row in zip(args.text, preds, strict=True):
            found = [lab for lab, v in zip(LABELS, row, strict=True) if v] or ["(none)"]
            print(f"{', '.join(found):<28} <- {text}")
        return

    df = load_dataset(args.input, require_labels=False)
    preds = np.asarray(model.predict(df["text"].tolist()), dtype=int)
    out = pd.concat([df[["id", "text"]], pd.DataFrame(preds, columns=list(LABELS))], axis=1)
    if args.output:
        out.to_csv(args.output, index=False)
        print(f"Wrote {len(out)} predictions to {args.output}")
    else:
        print(out.to_csv(index=False))


if __name__ == "__main__":
    main()
