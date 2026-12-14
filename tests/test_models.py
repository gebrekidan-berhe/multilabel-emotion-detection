import numpy as np
import pytest

from emotion_detection.data import deduplicate, label_matrix, train_test
from emotion_detection.metrics import evaluate
from emotion_detection.models import baselines


@pytest.fixture(scope="module")
def split(dataset):
    return train_test(deduplicate(dataset))


def test_majority_baseline_predicts_fear(split):
    train, test = split
    pred = baselines.MajorityLabelBaseline().fit(train["text"], label_matrix(train)).predict(
        test["text"])
    assert pred.shape == (len(test), 5)
    assert (pred == [0, 1, 0, 0, 0]).all()


def test_logreg_clearly_beats_majority_baseline(split):
    train, test = split
    y_train, y_test = label_matrix(train), label_matrix(test)
    model = baselines.tfidf_logreg(tune=False).fit(train["text"].tolist(), y_train)
    pred = model.predict(test["text"].tolist())
    assert set(np.unique(pred)) <= {0, 1}
    majority = np.tile([0, 1, 0, 0, 0], (len(test), 1))
    assert evaluate(y_test, pred)["macro_f1"] > 0.45
    assert evaluate(y_test, pred)["macro_f1"] > 2 * evaluate(y_test, majority)["macro_f1"]


@pytest.mark.neural
def test_tfidf_mlp_trains_saves_and_loads(split, tmp_path):
    pytest.importorskip("tensorflow")
    from emotion_detection.models.neural import TfidfMLPClassifier

    train, test = split
    small, val = train.iloc[:400], train.iloc[400:500]
    model = TfidfMLPClassifier(epochs=2, max_features=2000)
    model.fit(small["text"].tolist(), label_matrix(small), val["text"].tolist(), label_matrix(val))
    pred = model.predict(test["text"].tolist()[:20])
    assert pred.shape == (20, 5)

    model.save(tmp_path / "m")
    reloaded = TfidfMLPClassifier.load(tmp_path / "m")
    np.testing.assert_array_equal(reloaded.predict(test["text"].tolist()[:20]), pred)
