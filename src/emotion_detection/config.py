"""Project-wide constants: label set, paths and random seed."""

from __future__ import annotations

from pathlib import Path

# The English Track A training set ships five labels. The task description also
# lists "disgust", but that column is absent from the English data.
LABELS: tuple[str, ...] = ("anger", "fear", "joy", "sadness", "surprise")

SEED = 42
TEST_SIZE = 0.20  # held-out test split, as in the original project
VAL_SIZE = 0.15  # fraction of the training split used for early stopping / thresholds

ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "data" / "track-a.csv"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = ROOT / "reports" / "figures"
ARTIFACTS_DIR = ROOT / "artifacts"
