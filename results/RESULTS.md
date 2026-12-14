# Results

Held-out test set (20 %, seed 42). Macro-F1 is the official SemEval-2025 Task 11 metric; the 95 % confidence interval comes from 1,000 bootstrap resamples of the test texts. Hamming loss: lower is better; everything else: higher is better.

| Model | Macro-F1 | 95 % CI | Micro-F1 | Samples-F1 | Jaccard | Exact match | Hamming loss |
|---|---:|:---:|---:|---:|---:|---:|---:|
| BiLSTM (masked, weighted loss) | **0.533** | 0.51–0.56 | 0.594 | 0.556 | 0.452 | 0.142 | 0.352 |
| TF-IDF + Logistic Regression (recommended) | **0.527** | 0.50–0.55 | 0.585 | 0.515 | 0.434 | 0.209 | 0.276 |
| TF-IDF + MLP (submitted, repaired) | **0.523** | 0.50–0.55 | 0.565 | 0.522 | 0.433 | 0.164 | 0.350 |
| TF-IDF + Linear SVM | **0.479** | 0.44–0.51 | 0.561 | 0.484 | 0.419 | 0.239 | 0.264 |
| TF-IDF + Naive Bayes | **0.389** | 0.35–0.42 | 0.516 | 0.428 | 0.365 | 0.202 | 0.263 |
| BoW + Naive Bayes | **0.385** | 0.35–0.42 | 0.523 | 0.435 | 0.372 | 0.200 | 0.259 |
| Majority label (always 'fear') | **0.145** | 0.14–0.15 | 0.439 | 0.392 | 0.316 | 0.117 | 0.291 |
| LSTM (as submitted) | **0.145** | 0.14–0.15 | 0.439 | 0.392 | 0.316 | 0.117 | 0.291 |

## Per-label F1

| Model | anger | fear | joy | sadness | surprise |
|---|---:|---:|---:|---:|---:|
| BiLSTM (masked, weighted loss) | 0.281 | 0.727 | 0.519 | 0.506 | 0.631 |
| TF-IDF + Logistic Regression (recommended) | 0.275 | 0.681 | 0.475 | 0.563 | 0.640 |
| TF-IDF + MLP (submitted, repaired) | 0.289 | 0.696 | 0.447 | 0.506 | 0.679 |
| TF-IDF + Linear SVM | 0.247 | 0.703 | 0.402 | 0.525 | 0.517 |
| TF-IDF + Naive Bayes | 0.135 | 0.718 | 0.321 | 0.379 | 0.390 |
| BoW + Naive Bayes | 0.091 | 0.709 | 0.299 | 0.419 | 0.404 |
| Majority label (always 'fear') | 0.000 | 0.726 | 0.000 | 0.000 | 0.000 |
| LSTM (as submitted) | 0.000 | 0.726 | 0.000 | 0.000 | 0.000 |

## Recommended model — TF-IDF + Logistic Regression

| Emotion | Precision | Recall | F1 | Support | Threshold |
|---|---:|---:|---:|---:|---:|
| anger | 0.254 | 0.300 | 0.275 | 60 | 0.50 |
| fear | 0.698 | 0.665 | 0.681 | 313 | 0.50 |
| joy | 0.459 | 0.493 | 0.475 | 146 | 0.50 |
| sadness | 0.555 | 0.571 | 0.563 | 177 | 0.50 |
| surprise | 0.563 | 0.740 | 0.640 | 181 | 0.50 |

## Preprocessing ablation (TF-IDF + Logistic Regression)

Best mean macro-F1 over 5-fold cross-validation on the *training* split (the test set is not used for this choice).

| Stop-word removal | Porter stemming | CV macro-F1 | ± std |
|---|---|---:|---:|
| no | yes | 0.519 | 0.016 |
| yes | yes | 0.503 | 0.019 |
| no | no | 0.498 | 0.010 |
| yes | no | 0.475 | 0.012 |
