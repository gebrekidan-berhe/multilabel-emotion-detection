"""Text normalisation shared by every model.

The pipeline mirrors the one used in the project (lower-casing, removing
mentions/URLs/hashtag symbols, stop-word removal) with one deliberate fix:
negation words ("not", "no", "never", "n't" …) are *kept*. Standard stop-word
lists delete them, which throws away exactly the cue that turns "happy" into
"not happy".
"""

from __future__ import annotations

import re
from collections.abc import Iterable

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

NEGATIONS = frozenset(
    {"no", "not", "nor", "never", "none", "nobody", "nothing", "neither", "nowhere", "cannot"}
)
STOP_WORDS = frozenset(ENGLISH_STOP_WORDS) - NEGATIONS

_MENTION_URL_HASH = re.compile(r"@\w+|https?://\S+|www\.\S+|#")
_IRREGULAR_NT = {"can't": "can not", "can’t": "can not", "won't": "will not", "won’t": "will not"}
_CONTRACTION_NT = re.compile(r"n['’]t\b")
_NON_ALPHA = re.compile(r"[^a-z\s']")
_APOSTROPHE = re.compile(r"'")
_WS = re.compile(r"\s+")


def clean_text(text: str, remove_stopwords: bool = True, stem: bool = False) -> str:
    """Normalise one string.

    >>> clean_text("I can't believe it!! @bob http://x.co #wow")
    'not believe wow'
    """
    text = str(text).lower()
    text = _MENTION_URL_HASH.sub(" ", text)
    for contraction, expanded in _IRREGULAR_NT.items():
        text = text.replace(contraction, expanded)
    text = _CONTRACTION_NT.sub(" not", text)  # "didn't" -> "did not"
    text = _NON_ALPHA.sub(" ", text)
    text = _APOSTROPHE.sub("", text)
    tokens = _WS.sub(" ", text).strip().split()
    if remove_stopwords:
        tokens = [t for t in tokens if t not in STOP_WORDS]
    if stem:
        from nltk.stem import PorterStemmer  # no NLTK data download needed

        stemmer = PorterStemmer()
        tokens = [stemmer.stem(t) for t in tokens]
    return " ".join(tokens)


class TextCleaner(BaseEstimator, TransformerMixin):
    """scikit-learn wrapper around :func:`clean_text` for use inside a Pipeline."""

    def __init__(self, remove_stopwords: bool = True, stem: bool = False):
        self.remove_stopwords = remove_stopwords
        self.stem = stem

    def fit(self, X: Iterable[str], y=None):  # noqa: N803 - sklearn convention
        return self

    def transform(self, X: Iterable[str]) -> list[str]:  # noqa: N803
        return [clean_text(x, self.remove_stopwords, self.stem) for x in X]
