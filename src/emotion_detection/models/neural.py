"""Keras neural models: a recurrent (LSTM) model and a TF-IDF feed-forward network.

Both expose a small scikit-learn-like API (``fit`` / ``predict_proba`` /
``predict``) so the training script can treat every model the same way.

TensorFlow is imported lazily so that the classical part of the project works
without it.
"""

from __future__ import annotations

import contextlib
import json
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from emotion_detection.config import SEED
from emotion_detection.metrics import tune_thresholds
from emotion_detection.preprocessing import clean_text


def _tf():
    import tensorflow as tf

    tf.keras.utils.set_random_seed(SEED)
    with contextlib.suppress(Exception):  # not available in very old TF versions
        tf.config.experimental.enable_op_determinism()
    return tf


def positive_weights(y: np.ndarray, max_weight: float = 10.0) -> np.ndarray:
    """Per-label weight for positive examples: (#negatives / #positives), capped."""
    pos = y.sum(axis=0).astype(float)
    neg = len(y) - pos
    return np.clip(np.where(pos > 0, neg / np.maximum(pos, 1), 1.0), 1.0, max_weight)


def weighted_bce(pos_weight: np.ndarray):
    """Binary cross-entropy where errors on positive labels cost ``pos_weight[j]`` times more.

    The submitted version used a single *averaged* weight for every label; using
    one weight per label lets rare emotions (anger) get more emphasis than
    common ones (fear).
    """
    tf = _tf()
    w = tf.constant(pos_weight, dtype=tf.float32)

    def loss(y_true, y_pred):
        y_true = tf.cast(y_true, tf.float32)
        eps = tf.keras.backend.epsilon()
        y_pred = tf.clip_by_value(y_pred, eps, 1.0 - eps)
        per_elem = -(w * y_true * tf.math.log(y_pred) + (1.0 - y_true) * tf.math.log(1.0 - y_pred))
        return tf.reduce_mean(per_elem, axis=-1)

    return loss


@dataclass
class History:
    loss: list[float] = field(default_factory=list)
    val_loss: list[float] = field(default_factory=list)


class _KerasMultiLabel:
    """Shared fit/predict logic; subclasses implement ``_encode`` and ``_build``."""

    name = "keras"

    def __init__(self, weighted_loss: bool = True, tune_threshold: bool = True,
                 epochs: int = 60, batch_size: int = 32, patience: int = 6,
                 remove_stopwords: bool = True, learning_rate: float = 1e-3):
        self.weighted_loss = weighted_loss
        self.remove_stopwords = remove_stopwords
        self.learning_rate = learning_rate
        self.tune_threshold = tune_threshold
        self.epochs = epochs
        self.batch_size = batch_size
        self.patience = patience
        self.thresholds_: np.ndarray | None = None
        self.history_ = History()

    # -- hooks -------------------------------------------------------------
    def _fit_encoder(self, texts: list[str]) -> None:
        raise NotImplementedError

    def _encode(self, texts: list[str]) -> np.ndarray:
        raise NotImplementedError

    def _build(self, n_labels: int):
        raise NotImplementedError

    def _optimizer(self):
        return _tf().keras.optimizers.Adam(learning_rate=self.learning_rate)

    def _clean(self, texts) -> list[str]:
        return [clean_text(t, remove_stopwords=self.remove_stopwords) for t in texts]

    # -- public API --------------------------------------------------------
    def fit(self, texts, y, val_texts, val_y):
        tf = _tf()
        texts, val_texts = self._clean(texts), self._clean(val_texts)
        y, val_y = np.asarray(y, dtype="float32"), np.asarray(val_y, dtype="float32")

        self._fit_encoder(texts)
        x, x_val = self._encode(texts), self._encode(val_texts)

        loss = weighted_bce(positive_weights(y)) if self.weighted_loss else "binary_crossentropy"
        self.model_ = self._build(y.shape[1])
        self.model_.compile(optimizer=self._optimizer(), loss=loss)
        stop = tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=self.patience, restore_best_weights=True
        )
        h = self.model_.fit(
            x, y, validation_data=(x_val, val_y), epochs=self.epochs,
            batch_size=self.batch_size, callbacks=[stop], verbose=0,
        )
        self.history_ = History(h.history["loss"], h.history["val_loss"])

        val_prob = self.model_.predict(x_val, verbose=0)
        self.thresholds_ = (
            tune_thresholds(val_y.astype(int), val_prob)
            if self.tune_threshold
            else np.full(y.shape[1], 0.5)
        )
        return self

    def predict_proba(self, texts) -> np.ndarray:
        x = self._encode(self._clean(texts))
        return self.model_.predict(x, verbose=0)

    def predict(self, texts) -> np.ndarray:
        return (self.predict_proba(texts) >= self.thresholds_).astype(int)


class LSTMClassifier(_KerasMultiLabel):
    """Recurrent classifier over word sequences.

    ``faithful=True`` re-creates the submitted model exactly: Embedding(10k, 128)
    -> LSTM(128) -> LSTM(64) -> sigmoid, sequences padded at the end to the
    longest training text with no padding mask, plain binary cross-entropy and a
    0.5 threshold. It collapses to predicting only the majority label.

    ``faithful=False`` is the repaired version: padding is masked, a single small
    bidirectional LSTM is used (the data has only ~1,900 training sentences),
    stop-words are kept, and it is trained with the class-weighted loss and
    per-label thresholds. Its size was chosen on the validation split.
    """

    def __init__(self, faithful: bool = False, **kw):
        if faithful:
            defaults = {"weighted_loss": False, "tune_threshold": False, "batch_size": 64,
                        "patience": 5, "epochs": 40}
            self.vocab_size, self.emb_dim = 10_000, 128
        else:
            defaults = {"remove_stopwords": False, "learning_rate": 2e-3}
            self.vocab_size, self.emb_dim = 3_000, 32
        super().__init__(**{**defaults, **kw})
        self.faithful = faithful
        self.name = "lstm_submitted" if faithful else "bilstm_improved"

    def _fit_encoder(self, texts):
        tf = _tf()
        lengths = [len(t.split()) for t in texts]
        # The submitted model padded every sequence to the longest training text.
        self.max_len_ = max(lengths) if self.faithful else int(np.percentile(lengths, 99)) + 1
        self.vectorizer_ = tf.keras.layers.TextVectorization(
            max_tokens=self.vocab_size, output_sequence_length=self.max_len_
        )  # pads at the end ("post"), like the original Tokenizer + pad_sequences
        self.vectorizer_.adapt(texts)

    def _encode(self, texts):
        return self.vectorizer_(np.array(texts, dtype=object)).numpy()

    def _build(self, n_labels):
        tf = _tf()
        L = tf.keras.layers
        if self.faithful:
            body = [
                L.Embedding(self.vocab_size, self.emb_dim),
                L.LSTM(128, return_sequences=True),
                L.Dropout(0.5),
                L.LSTM(64),
                L.Dropout(0.3),
            ]
        else:
            body = [
                L.Embedding(self.vocab_size, self.emb_dim, mask_zero=True),
                L.SpatialDropout1D(0.5),
                L.Bidirectional(L.LSTM(16)),
                L.Dropout(0.5),
            ]
        return tf.keras.Sequential(
            [L.Input(shape=(self.max_len_,)), *body, L.Dense(n_labels, activation="sigmoid")]
        )


class TfidfMLPClassifier(_KerasMultiLabel):
    """TF-IDF (10k features) -> Dense(128) -> Dense(100) -> sigmoid with weighted BCE.

    This is the architecture the project submitted as its best system, with
    per-label (instead of averaged) loss weights, uni+bigram features,
    stop-words kept and per-label thresholds tuned on the validation split.
    """

    name = "tfidf_mlp"

    def __init__(self, max_features: int = 10_000, **kw):
        kw.setdefault("remove_stopwords", False)
        super().__init__(**kw)
        self.max_features = max_features

    def _fit_encoder(self, texts):
        self.vectorizer_ = TfidfVectorizer(
            max_features=self.max_features, ngram_range=(1, 2), sublinear_tf=True
        )
        self.vectorizer_.fit(texts)

    def _encode(self, texts):
        return self.vectorizer_.transform(texts).toarray().astype("float32")

    def _optimizer(self):
        return _tf().keras.optimizers.RMSprop(learning_rate=self.learning_rate)

    def _build(self, n_labels):
        L = _tf().keras.layers
        return _tf().keras.Sequential(
            [
                L.Input(shape=(len(self.vectorizer_.vocabulary_),)),
                L.Dense(128, activation="relu"),
                L.Dropout(0.5),
                L.Dense(100, activation="relu"),
                L.Dropout(0.3),
                L.Dense(n_labels, activation="sigmoid"),
            ]
        )

    # -- persistence -------------------------------------------------------
    def save(self, directory: str | Path) -> None:
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        self.model_.save(d / "model.keras")
        joblib.dump(self.vectorizer_, d / "tfidf.joblib")
        (d / "thresholds.json").write_text(json.dumps(self.thresholds_.tolist()))
        (d / "config.json").write_text(json.dumps({"remove_stopwords": self.remove_stopwords}))

    @classmethod
    def load(cls, directory: str | Path) -> TfidfMLPClassifier:
        tf = _tf()
        d = Path(directory)
        obj = cls(**json.loads((d / "config.json").read_text()))
        # Inference only: the custom loss is not needed, so skip compilation.
        obj.model_ = tf.keras.models.load_model(d / "model.keras", compile=False)
        obj.vectorizer_ = joblib.load(d / "tfidf.joblib")
        obj.thresholds_ = np.array(json.loads((d / "thresholds.json").read_text()))
        return obj
