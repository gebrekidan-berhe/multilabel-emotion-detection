import pandas as pd
import pytest

from emotion_detection.config import DATA_PATH, LABELS


@pytest.fixture(scope="session")
def dataset():
    from emotion_detection.data import load_dataset

    return load_dataset(DATA_PATH)


@pytest.fixture
def tiny_csv(tmp_path):
    rows = [
        ("a1", "I am so happy and excited today!", 0, 0, 1, 0, 1),
        ("a2", "This is terrifying, I can't stop shaking.", 0, 1, 0, 0, 0),
        ("a3", "I'm furious that they lied to me.", 1, 0, 0, 0, 0),
        ("a4", "I miss her so much, it hurts.", 0, 0, 0, 1, 0),
        ("a5", "I'm furious that they lied to me!", 1, 0, 0, 0, 0),
    ]
    df = pd.DataFrame(rows, columns=["id", "text", *LABELS])
    df["Unnamed: 7"] = None  # stray spreadsheet column, must be ignored
    path = tmp_path / "tiny.csv"
    df.to_csv(path, index=False)
    return path
