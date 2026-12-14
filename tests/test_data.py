import numpy as np
import pandas as pd
import pytest

from emotion_detection.config import LABELS
from emotion_detection.data import deduplicate, label_matrix, load_dataset, train_test


def test_shipped_dataset_shape(dataset):
    assert len(dataset) == 2768
    assert list(dataset.columns) == ["id", "text", *LABELS]
    assert dataset["id"].is_unique
    assert label_matrix(dataset).sum(axis=0).tolist() == [333, 1611, 674, 878, 839]


def test_loader_ignores_stray_columns(tiny_csv):
    df = load_dataset(tiny_csv)
    assert list(df.columns) == ["id", "text", *LABELS]


def test_loader_rejects_non_binary_labels(tmp_path):
    path = tmp_path / "bad.csv"
    pd.DataFrame({"id": ["x"], "text": ["t"], **{lab: [2] for lab in LABELS}}).to_csv(path)
    with pytest.raises(ValueError, match="binary"):
        load_dataset(path)


def test_loader_accepts_unlabeled_file(tmp_path):
    path = tmp_path / "unlabeled.csv"
    pd.DataFrame({"text": ["hello", "world"]}).to_csv(path, index=False)
    df = load_dataset(path, require_labels=False)
    assert df["id"].tolist() == ["row_00000", "row_00001"]


def test_deduplicate_uses_cleaned_text(tiny_csv):
    df = deduplicate(load_dataset(tiny_csv))
    assert len(df) == 4  # a3 and a5 differ only by punctuation


def test_split_is_deterministic_and_disjoint(dataset):
    a_train, a_test = train_test(dataset)
    b_train, b_test = train_test(dataset)
    assert a_test["id"].tolist() == b_test["id"].tolist()
    assert not set(a_train["id"]) & set(a_test["id"])
    assert len(a_test) == pytest.approx(0.2 * len(dataset), abs=1)
    assert isinstance(label_matrix(a_test), np.ndarray)
