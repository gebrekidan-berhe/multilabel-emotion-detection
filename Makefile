PY ?= python

.PHONY: install eda train train-classical predict test lint format all clean

install:          ## install the package with neural + dev extras
	$(PY) -m pip install -e ".[neural,dev]"

eda:              ## dataset statistics and figures
	$(PY) -m emotion_detection.eda

train:            ## train + evaluate all models, write results/ and figures
	$(PY) -m emotion_detection.train

train-classical:  ## classical models only (no TensorFlow needed)
	$(PY) -m emotion_detection.train --skip-neural

predict:          ## example prediction with the saved final model
	$(PY) -m emotion_detection.predict --text "I can't believe they cancelled the trip, I was so looking forward to it."

test:
	$(PY) -m pytest

lint:
	$(PY) -m ruff check src tests

format:
	$(PY) -m ruff format src tests

all: eda train test

clean:
	rm -rf artifacts .pytest_cache .ruff_cache build dist src/*.egg-info
