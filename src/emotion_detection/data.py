"""Loading, validating and splitting the Track A dataset."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from emotion_detection.config import LABELS, SEED, TEST_SIZE
from emotion_detection.preprocessing import clean_text

REQUIRED_COLUMNS = ("id", "text", *LABELS)


def load_dataset(path: str | Path, require_labels: bool = True) -> pd.DataFrame:
    """Read a Track A CSV and return a validated frame.

    Only the ``id``, ``text`` and label columns are kept, so stray spreadsheet
    columns (``Unnamed: 7`` …) are ignored. With ``require_labels=False`` a file
    that has only ``id``/``text`` (e.g. an unlabeled test set) is accepted.
    """
    df = pd.read_csv(path)
    df.columns = [str(c).strip().lower() for c in df.columns]

    needed = REQUIRED_COLUMNS if require_labels else ("text",)
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise ValueError(f"{path}: missing required column(s): {missing}")

    keep = [c for c in REQUIRED_COLUMNS if c in df.columns]
    df = df[keep].copy()
    if "id" not in df.columns:
        df.insert(0, "id", [f"row_{i:05d}" for i in range(len(df))])

    df["text"] = df["text"].fillna("").astype(str)
    if require_labels:
        labels = df[list(LABELS)]
        if labels.isna().any().any():
            raise ValueError(f"{path}: label columns contain missing values")
        if not labels.isin([0, 1]).all().all():
            raise ValueError(f"{path}: label columns must be binary (0/1)")
        df[list(LABELS)] = labels.astype(int)
    return df.reset_index(drop=True)


def deduplicate(df: pd.DataFrame) -> pd.DataFrame:
    """Drop rows whose *cleaned* text is identical, keeping the first.

    Done before the train/test split so that the same sentence can never appear
    on both sides (which would inflate test scores).
    """
    key = df["text"].map(clean_text)
    return df.loc[~key.duplicated()].reset_index(drop=True)


def label_matrix(df: pd.DataFrame) -> np.ndarray:
    return df[list(LABELS)].to_numpy(dtype=int)


def train_test(
    df: pd.DataFrame, test_size: float = TEST_SIZE, seed: int = SEED
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Random 80/20 split (seeded), matching the original experimental setup."""
    train, test = train_test_split(df, test_size=test_size, random_state=seed, shuffle=True)
    return train.reset_index(drop=True), test.reset_index(drop=True)
