import numpy as np
import pytest

from emotion_detection.metrics import bootstrap_ci, evaluate, per_label, tune_thresholds


def test_perfect_predictions():
    y = np.array([[1, 0, 1, 0, 0], [0, 1, 0, 0, 1]])
    m = evaluate(y, y)
    assert m["exact_match"] == 1.0
    assert m["hamming_loss"] == 0.0
    assert m["micro_f1"] == 1.0


def test_known_values():
    y_true = np.array([[1, 0, 0, 0, 0], [0, 1, 0, 0, 0]])
    y_pred = np.array([[1, 1, 0, 0, 0], [0, 1, 0, 0, 0]])
    m = evaluate(y_true, y_pred)
    assert m["exact_match"] == 0.5
    assert m["hamming_loss"] == pytest.approx(1 / 10)
    assert m["jaccard_samples"] == pytest.approx((0.5 + 1.0) / 2)
    assert per_label(y_true, y_pred)["fear"]["precision"] == 0.5


def test_tune_thresholds_finds_separating_cutoff():
    y = np.array([[1], [1], [0], [0]])
    prob = np.array([[0.35], [0.30], [0.20], [0.10]])
    t = tune_thresholds(y, prob)
    assert 0.20 < t[0] <= 0.30


def test_bootstrap_ci_brackets_point_estimate():
    rng = np.random.default_rng(1)
    y_true = rng.integers(0, 2, (300, 5))
    y_pred = np.where(rng.random((300, 5)) < 0.8, y_true, 1 - y_true)
    lo, hi = bootstrap_ci(y_true, y_pred, n_boot=200)
    point = evaluate(y_true, y_pred)["macro_f1"]
    assert lo < point < hi
    assert hi - lo < 0.15
