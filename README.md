# Multi-label Emotion Detection in Text (SemEval-2025 Task 11, Track A)

![Python](https://img.shields.io/badge/python-3.10–3.12-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.5+-orange)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.16+-ff6f00)
![Tests](https://img.shields.io/badge/tests-23%20passing-brightgreen)
![License](https://img.shields.io/badge/license-MIT-lightgrey)

This repository predicts which of five emotions (**anger, fear, joy, sadness,
surprise**) a short English text expresses. A text can express several of them
at once, or none. I compare classical baselines with two neural models under
one reproducible evaluation protocol, find out why the LSTM I first submitted
collapsed to a single label, and fix it.

> **Result:** after the fixes, three different model families reach
> **macro-F1 ≈ 0.53** on the held-out test set, against **0.145** for the
> submitted LSTM and **0.46** for the submitted TF-IDF network. Their 95 %
> confidence intervals overlap, so I recommend the simplest of the three:
> TF-IDF + logistic regression.

<p align="center"><img src="reports/figures/model_comparison.png" width="720" alt="Macro-F1 of every model on the held-out test set, with 95% bootstrap confidence intervals"></p>

---

## Contents

[Highlights](#highlights) · [The task and the data](#the-task-and-the-data) ·
[Approach](#approach) · [Results](#results) · [What I learned](#what-i-learned) ·
[Quick start](#quick-start) · [Project structure](#project-structure) ·
[Project history](#project-history) · [Limitations and next steps](#limitations-and-next-steps)

## Highlights

- **End-to-end multi-label NLP pipeline**: data validation, text normalisation,
  seven models, multi-label metrics, error analysis and a prediction CLI.
- **A model failure diagnosed and fixed.** The submitted LSTM predicted "fear"
  for every text. The causes were end-padding without a mask, an unweighted loss
  and too many parameters for ~1,900 training sentences. Fixing them raised
  macro-F1 from 0.145 to 0.533.
- **Imbalance handled in the loss.** A per-label weighted binary cross-entropy
  plus per-label decision thresholds tuned on a validation split. In a
  validation experiment, the weighting alone moved a BiLSTM from macro-F1 0.19
  to 0.46.
- **Evaluation with confidence intervals.** One split for every model, no
  tuning on the test set, preprocessing chosen by 5-fold cross-validation, and
  bootstrap confidence intervals so that small differences are not over-read.
- **Engineering**: installable package, CLI entry points, 23 unit tests, ruff
  linting, GitHub Actions CI, deterministic seeds and a Makefile.
- **Documented trial and error**: the [experiment log](experiments/README.md)
  lists the original scripts and the 12 bugs or methodological problems I
  found when reviewing them.

## The task and the data

[SemEval-2025 Task 11](https://github.com/emotion-analysis-project/SemEval2025-Task11),
Track A: given a sentence, predict for each emotion whether the *speaker* is
perceived to feel it. The official metric is **macro-averaged F1**, so every
emotion counts equally, however rare it is.

The English training set has **2,768** sentences, mostly first-person narratives
(*"Then the screaming started."*). See the [data card](data/README.md) for
details.

| | |
|---|---|
| Labels per text | 0: 239 · 1: 1,141 · 2: 1,031 · 3+: 357 (mean 1.57) |
| Imbalance | fear 58 %, sadness 32 %, surprise 30 %, joy 24 %, anger **12 %** |
| Correlation | fear co-occurs with sadness (682) and surprise (585); joy and anger almost never co-occur (7) |

<p align="center">
<img src="reports/figures/label_distribution.png" width="440" alt="Number of texts per emotion">
<img src="reports/figures/label_cooccurrence.png" width="330" alt="Emotion co-occurrence heatmap">
</p>

## Approach

**Preprocessing** ([`preprocessing.py`](src/emotion_detection/preprocessing.py)):
lower-casing, removal of mentions, URLs and `#`, expansion of contractions
(*didn't → did not*) and optional stop-word removal and Porter stemming. Standard
stop-word lists delete negations, so the list used here keeps them. Otherwise
*"not happy"* would become *"happy"*.

**Protocol** ([`data.py`](src/emotion_detection/data.py), [`train.py`](src/emotion_detection/train.py)):
exact duplicates (after cleaning) are removed *before* splitting, so the same
sentence cannot appear in both train and test. Then comes a seeded 80/20
train/test split: 2,193 / 549 texts. The neural models carve a 15 % validation
split out of the training data for early stopping and threshold tuning. The
test set is used once, for the final scores.

| Model | Representation | Multi-label strategy | Imbalance handling |
|---|---|---|---|
| Majority label | none | always predict labels present in > 50 % of texts ("fear") | none |
| Naive Bayes | bag of words / TF-IDF | one-vs-rest | none |
| Linear SVM | TF-IDF 1–2-grams | one-vs-rest | `class_weight="balanced"` |
| **Logistic Regression** | TF-IDF; n-grams, C, stop-words and stemming chosen by 5-fold CV | one-vs-rest | `class_weight="balanced"` |
| LSTM (as submitted) | 10k-word embedding, 2 × LSTM | 5 sigmoid outputs | none |
| BiLSTM (repaired) | 3k-word embedding, masked padding, 1 × BiLSTM(16) | 5 sigmoid outputs | per-label weighted BCE + tuned thresholds |
| TF-IDF MLP | TF-IDF 1–2-grams → Dense(128) → Dense(100) | 5 sigmoid outputs | per-label weighted BCE + tuned thresholds |

The **weighted loss** multiplies the error on positive examples of emotion *j*
by `#negatives_j / #positives_j`, which is about 7 for anger and 1 for fear. Without
it, a network on this data gets the lowest loss by never predicting rare
emotions.

## Results

Held-out test set (549 texts). The full tables, including per-label precision
and recall, are in [`results/RESULTS.md`](results/RESULTS.md); machine-readable
results are in [`results/metrics.json`](results/metrics.json).

| Model | Macro-F1 | 95 % CI | Micro-F1 | Exact match | Hamming loss ↓ |
|---|---:|:---:|---:|---:|---:|
| BiLSTM (masked, weighted loss) | **0.533** | 0.51–0.56 | 0.594 | 0.142 | 0.352 |
| **TF-IDF + Logistic Regression** (recommended) | **0.527** | 0.50–0.55 | 0.585 | 0.209 | 0.276 |
| TF-IDF + MLP (submitted architecture, repaired) | **0.523** | 0.50–0.55 | 0.565 | 0.164 | 0.350 |
| TF-IDF + Linear SVM | 0.479 | 0.44–0.51 | 0.561 | 0.239 | 0.264 |
| TF-IDF + Naive Bayes | 0.389 | 0.35–0.42 | 0.516 | 0.202 | 0.263 |
| BoW + Naive Bayes | 0.385 | 0.35–0.42 | 0.523 | 0.200 | 0.259 |
| LSTM (as submitted) | 0.145 | 0.14–0.15 | 0.439 | 0.117 | 0.291 |
| Majority label (always "fear") | 0.145 | 0.14–0.15 | 0.439 | 0.117 | 0.291 |

<p align="center">
<img src="reports/figures/per_label_f1.png" width="640" alt="F1 per emotion for the three best models">
</p>

**Why logistic regression is the recommended model.** Its macro-F1 is within the
confidence interval of the best model. It has the best exact-match and
Hamming loss of the three, trains in seconds, is 0.2 MB, and needs no
TensorFlow. The neural models give no measurable gain on 2,000 training
sentences, so the extra complexity is not worth it.

Preprocessing ablation (5-fold CV on the training split only): keeping
stop-words and applying Porter stemming works best (CV macro-F1 0.519 vs. 0.475
for stop-word removal without stemming). On sentences this short, function
words such as *I*, *was* and *just* still carry signal.

<p align="center">
<img src="reports/figures/confusion_matrices.png" width="900" alt="Per-emotion confusion matrices for logistic regression">
<img src="reports/figures/learning_curves.png" width="900" alt="Training and validation loss of the neural models">
</p>

The learning curves show the submitted LSTM's loss flattening at the
label-prior level within two epochs. The repaired models do learn, but begin
to overfit after 6–7 epochs. Early stopping restores the weights from the
point marked on each curve.

## What I learned

1. **Check the majority baseline first.** The submitted LSTM looked like it was
   working (accuracy above 70 %), but it matched the "always fear" baseline
   exactly. Macro-F1 and per-label scores show this at once. Accuracy hides it.
2. **With imbalanced multi-label data, the loss is what matters.** In a
   validation experiment, an otherwise identical BiLSTM scored 0.19 macro-F1
   with plain BCE and 0.46 with the per-label weighted loss.
3. **Padding and masking matter.** Padding a 7-word sentence with about 40
   trailing zeros and no mask leaves the LSTM's final state dominated by
   padding.
4. **Each metric rewards different behaviour.** Thresholds tuned for per-label
   F1 make the neural models predict about 3 emotions per text (2.8 for the
   MLP, 3.3 for the BiLSTM on validation data), against 1.5 in the gold data. Macro-F1 goes up and exact match goes down. The metric you
   optimise should be the one the application needs.
5. **Report uncertainty.** On 549 test texts, a difference of 0.01 macro-F1 is
   noise. Without the confidence intervals I would have declared a "best model"
   that is not actually better.
6. **Fit preprocessing inside cross-validation.** My first notebook fitted
   TF-IDF on the whole dataset before splitting, which leaks test data into
   training. The experiment log lists the other issues I found.

## Quick start

```bash
git clone <this-repo-url> && cd multilabel-emotion-detection
python -m venv .venv && source .venv/bin/activate      # Python 3.10–3.12
pip install -e ".[neural,dev]"                          # drop "neural" for classical models only

make eda      # dataset statistics + figures   -> results/dataset_stats.json, reports/figures/
make train    # trains all 8 models (~1.5 min on a laptop CPU) -> results/, reports/figures/, artifacts/
make test     # 23 unit tests
```

Predict with the trained model:

```console
$ python -m emotion_detection.predict --text "He lied to my face again, and I just snapped." \
      "I miss my grandmother every single day."
anger, sadness               <- He lied to my face again, and I just snapped.
joy, sadness                 <- I miss my grandmother every single day.

$ python -m emotion_detection.predict --input new_texts.csv --output predictions.csv
$ python -m emotion_detection.predict --model mlp --text "..."    # TF-IDF neural network instead
```

These outputs are not cherry-picked. The first looks right. The second adds
"joy", which most readers would not, probably because of the warm vocabulary
(*grandmother*, *every day*). It is a typical error for a bag-of-words model:
it sees the words but not the stance.

All results are deterministic (seed 42, TensorFlow op determinism): re-running
`make train` reproduces the numbers above exactly on the same platform.

## Project structure

```
├── data/                      # Track A training data (CC BY 4.0) + data card
├── src/emotion_detection/
│   ├── config.py              # labels, paths, seed, split sizes
│   ├── data.py                # loading, validation, de-duplication, split
│   ├── preprocessing.py       # text normalisation (sklearn transformer)
│   ├── metrics.py             # multi-label metrics, threshold tuning, bootstrap CI
│   ├── models/
│   │   ├── baselines.py       # majority, Naive Bayes, SVM, logistic regression
│   │   └── neural.py          # LSTM / BiLSTM, TF-IDF MLP, weighted BCE loss
│   ├── eda.py                 # `emotion-eda`     dataset analysis
│   ├── train.py               # `emotion-train`   train + evaluate everything
│   ├── predict.py             # `emotion-predict` CLI and predict(file_path) API
│   └── plots.py               # figures
├── tests/                     # pytest suite (data, preprocessing, metrics, models, CLI)
├── results/                   # RESULTS.md, metrics.json, error_analysis.md, dataset_stats.json
├── reports/figures/           # all figures used in this README
├── experiments/               # original course scripts + experiment log
├── .github/workflows/ci.yml   # lint, tests and a training smoke test on Python 3.11/3.12
├── Makefile · pyproject.toml · requirements.txt · CITATION.cff · LICENSE
```

## Project history

This started as my project for the course **Introduction to Natural Language
Processing** (Prof. Dr. Daniel Braun, Philipps-Universität Marburg, summer
semester 2025). The course registered it as a group project. I wrote all the
code, ran all the experiments and wrote the proposal and the final report.

| Stage | What happened |
|---|---|
| **Proposal** (May 2025) | Task description, dataset analysis (label imbalance, co-occurrence, text length), plan: BoW/TF-IDF + one-vs-rest Naive Bayes and logistic regression, evaluated with macro/micro-F1, Jaccard, exact match, per-label scores, confusion matrices and error analysis |
| **Experiments** (June–July 2025) | Five iterations: classical pipelines, a CNN, an LSTM, a BiGRU and a TF-IDF network with a custom weighted loss. See the [experiment log](experiments/README.md) |
| **Final report** (July 2025) | Submitted the LSTM and the TF-IDF network. The network was best (macro-F1 0.46); the LSTM only ever predicted "fear" |
| **This repository** | Turned the scripts into a tested package, delivered everything the proposal promised, found and fixed the bugs above, and explained the LSTM failure |

## Limitations and next steps

- **Small data.** 2,193 training sentences is little for learning word
  representations from scratch, and out-of-vocabulary words such as
  *championship* are common at prediction time. The obvious next step is a
  pretrained transformer (e.g. fine-tuning RoBERTa), as most of the top-ranked
  SemEval-2025 systems did.
- **Anger stays hard** (F1 ≈ 0.28): it is the rarest label (12 %) and is often
  expressed implicitly.
- **Random split.** I did not use iterative stratification for multi-label
  data, so rare label combinations may be unevenly split. The scores come from a
  single split. Repeated cross-validation would give tighter estimates.
- **Threshold choice** trades exact match for macro-F1 (see above). A
  production system should tune it for its own cost of false positives vs.
  false negatives.
- The *disgust* label in the task description is not in the English data, so
  it is not modelled.

## Acknowledgements and license

The data comes from the SemEval-2025 Task 11 organisers ([Muhammad et al., 2025](https://aclanthology.org/2025.semeval-1.327/))
and is released under CC BY 4.0. See [`data/README.md`](data/README.md) for the
citation. The code is released under the [MIT License](LICENSE).
