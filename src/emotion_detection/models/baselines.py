"""Classical baselines, each wrapped as a one-vs-rest (binary relevance) pipeline.

One independent binary classifier is trained per emotion, which is the
standard way to turn a single-label learner into a multi-label one.
"""

from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.multiclass import OneVsRestClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from emotion_detection.config import SEED
from emotion_detection.preprocessing import TextCleaner


class MajorityLabelBaseline(BaseEstimator, ClassifierMixin):
    """Predicts, for every text, each label that is positive in >50% of training rows.

    On this dataset that means "always fear": the floor any real model must beat.
    """

    def fit(self, X, y):  # noqa: N803
        self.positive_ = (np.asarray(y).mean(axis=0) > 0.5).astype(int)
        return self

    def predict(self, X):  # noqa: N803
        return np.tile(self.positive_, (len(X), 1))


def bow_naive_bayes() -> Pipeline:
    return Pipeline(
        [
            ("clean", TextCleaner()),
            ("vec", CountVectorizer(min_df=1)),
            ("clf", OneVsRestClassifier(MultinomialNB())),
        ]
    )


def tfidf_naive_bayes() -> Pipeline:
    return Pipeline(
        [
            ("clean", TextCleaner()),
            ("vec", TfidfVectorizer(sublinear_tf=True)),
            ("clf", OneVsRestClassifier(MultinomialNB(alpha=0.1))),
        ]
    )


def tfidf_logreg(tune: bool = True) -> Pipeline | GridSearchCV:
    """TF-IDF n-grams + class-balanced logistic regression, optionally grid-searched."""
    pipe = Pipeline(
        [
            ("clean", TextCleaner()),
            ("vec", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=1)),
            (
                "clf",
                OneVsRestClassifier(
                    LogisticRegression(class_weight="balanced", max_iter=2000, C=4.0)
                ),
            ),
        ]
    )
    if not tune:
        return pipe
    # Preprocessing choices are tuned too (5-fold CV on the training split only),
    # instead of being picked by looking at test scores.
    grid = {
        "clean__remove_stopwords": [True, False],
        "clean__stem": [False, True],
        "vec__ngram_range": [(1, 1), (1, 2)],
        "clf__estimator__C": [0.5, 1.0, 2.0, 4.0],
    }
    cv = KFold(n_splits=5, shuffle=True, random_state=SEED)
    return GridSearchCV(pipe, grid, scoring="f1_macro", cv=cv, n_jobs=-1)


def tfidf_linear_svm() -> Pipeline:
    return Pipeline(
        [
            ("clean", TextCleaner()),
            ("vec", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
            ("clf", OneVsRestClassifier(LinearSVC(class_weight="balanced", C=0.5))),
        ]
    )
