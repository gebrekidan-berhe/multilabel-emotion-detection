import joblib
import numpy as np
import pandas as pd

from emotion_detection import predict as predict_mod
from emotion_detection.config import LABELS
from emotion_detection.data import label_matrix
from emotion_detection.models import baselines


def _train_small_logreg(dataset, artifacts):
    sample = dataset.sample(600, random_state=0)
    model = baselines.tfidf_logreg(tune=False).fit(sample["text"].tolist(), label_matrix(sample))
    artifacts.mkdir()
    joblib.dump(model, artifacts / "tfidf_logreg.joblib")


def test_predict_function_returns_binary_matrix(dataset, tmp_path):
    artifacts = tmp_path / "artifacts"
    _train_small_logreg(dataset, artifacts)
    src = tmp_path / "in.csv"
    pd.DataFrame({"id": ["a", "b"], "text": ["I am terrified", "What a lovely day"]}).to_csv(
        src, index=False)

    preds = predict_mod.predict(src, predict_mod.load_model("logreg", artifacts))
    assert preds.shape == (2, len(LABELS))
    assert set(np.unique(preds)) <= {0, 1}


def test_cli_writes_csv(dataset, tmp_path):
    artifacts = tmp_path / "artifacts"
    _train_small_logreg(dataset, artifacts)
    src, out = tmp_path / "in.csv", tmp_path / "out.csv"
    pd.DataFrame({"text": ["I am terrified", "What a lovely day"]}).to_csv(src, index=False)

    predict_mod.main(["--input", str(src), "--output", str(out), "--artifacts", str(artifacts)])
    df = pd.read_csv(out)
    assert list(df.columns) == ["id", "text", *LABELS]
    assert len(df) == 2
