import pytest

from emotion_detection.preprocessing import STOP_WORDS, TextCleaner, clean_text


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("Hello @user check http://t.co/x #Blessed", "hello check blessed"),
        ("I didn't like it", "did not like"),
        ("I can't and won't", "not not"),
        ("WHAT?!  123  wow...", "wow"),
        ("", ""),
    ],
)
def test_clean_text(raw, expected):
    assert clean_text(raw) == expected


def test_negations_survive_stopword_removal():
    for word in ("not", "no", "never", "nothing"):
        assert word not in STOP_WORDS
    assert "not" in clean_text("I am not happy").split()


def test_stemming_is_optional():
    assert clean_text("crying loudly", stem=True) == "cri loudli"
    assert clean_text("crying loudly") == "crying loudly"


def test_text_cleaner_is_sklearn_transformer():
    out = TextCleaner().fit_transform(["The CAT sat", "on the mat"])
    assert out == ["cat sat", "mat"]
