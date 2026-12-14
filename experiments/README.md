# Experiment log

This folder keeps the scripts from the original course project, in the order I
wrote them, without changes (apart from removing a private notebook link).
They are kept for transparency and **are not maintained**. Some of them crash or
contain the bugs described below. The maintained code is in
[`src/emotion_detection`](../src/emotion_detection).

Re-reading these scripts later was useful in itself. Several of the problems
below explain results that looked odd at the time, and each one led to a
design decision in the refactored code.

| # | Script | What I tried | What I learned |
|---|---|---|---|
| 1 | [`01_colab_nb_logreg_cnn.py`](archive/01_colab_nb_logreg_cnn.py) | First Colab notebook: lemmatisation, TF-IDF (5k features), one-vs-rest Naive Bayes and Logistic Regression (C tuned by grid search), then a 1-D CNN | Plain NB/LR reach only 17–25 % exact match, and NB almost never predicts the minority emotions. `RandomOverSampler` cannot handle multi-label targets, so I removed it. |
| 2 | [`02_sklearn_pipelines_gridsearch.py`](archive/02_sklearn_pipelines_gridsearch.py) | scikit-learn `Pipeline`s: BoW + NB, TF-IDF + NB, TF-IDF 1–3-grams + LR (grid search over n-grams, `max_df`, C), TF-IDF + Linear SVM | Pipelines keep the vectoriser inside cross-validation. LR is the strongest classical model. The target in the script, ≥ 50 % exact match, was out of reach. |
| 3 | [`03_lstm_and_tfidf_ann.py`](archive/03_lstm_and_tfidf_ann.py) | Two-layer LSTM; a TF-IDF feed-forward network with a custom class-weighted binary cross-entropy | The weighted loss helps the minority emotions. The LSTM predicts only the majority class. |
| 4 | [`04_bigru_class_weights.py`](archive/04_bigru_class_weights.py) | Bidirectional GRU with `compute_class_weight`, as an alternative to the custom loss | Keras' `class_weight` is not a per-label positive weight for multi-label targets (see below). This was a dead end. |
| 5 | [`05_final_submission.py`](archive/05_final_submission.py) | Submitted system: the LSTM and TF-IDF network from (3), with the `predict(file_path)` function the course required | The TF-IDF network was reported as the best model (macro-F1 0.46). |

## Issues found when reviewing the archived code

These are fixed in the maintained package. The file and test that cover each
fix are listed in the last column.

| Script | Issue | Effect | Fix |
|---|---|---|---|
| 1 | The TF-IDF vectoriser is fitted on the **whole** dataset before the train/test split | Test-set vocabulary and IDF statistics leak into training | Vectorisers live inside `Pipeline`s / are fitted on train only ([`baselines.py`](../src/emotion_detection/models/baselines.py)) |
| 1 | The CNN puts TF-IDF *weights* (floats) into an `Embedding` layer, which expects integer token ids | The network sees almost nothing but index 0 and collapses to "always fear" (exact match 0.159) | The recurrent model uses `TextVectorization` token ids ([`neural.py`](../src/emotion_detection/models/neural.py)) |
| 2 | `read_csv(skiprows=4, header=None)`: the comment assumes 3 extra header rows, but the file has one header row | The first 3 training examples are silently dropped | Columns are selected by name and validated ([`data.py`](../src/emotion_detection/data.py), `tests/test_data.py`) |
| 3, 5 | A Keras metric function named `f1_score` is defined half-way through the script and shadows scikit-learn's `f1_score` | In (3) the last line fails with `TypeError`; in (5) the call was removed instead of fixed | Metrics live in one module ([`metrics.py`](../src/emotion_detection/metrics.py)) |
| 3, 5 | `loss, _, accuracy = model.evaluate(...)`, but Keras returns `[loss, accuracy, f1]` | The value printed as "Test Accuracy" is actually the batch-averaged F1 metric | Every model is scored by the same `evaluate()` on the same predictions |
| 3, 5 | The LSTM pads every sentence *at the end* to the longest training text (48 tokens after stop-word removal), with **no padding mask** and unweighted loss | A typical sentence has 7 remaining words, so the LSTM reads about 40 padding steps after the real content. It learns to output the label prior: "fear" for every text | Padding mask, a smaller bidirectional LSTM and the weighted loss: macro-F1 0.145 → 0.533 |
| 3, 5 | The weighted loss uses one *averaged* positive weight for all five emotions | Rare emotions (anger: 12 %) get the same boost as common ones (fear: 58 %) | One weight per label, `#neg / #pos`, capped at 10 |
| 4 | `compute_class_weight` on the flattened label matrix returns weights for the *values* 0 and 1, but for 2-D targets Keras looks up `class_weight` by the `argmax` of each label row (it assumes one-hot targets) | Each text is weighted by whether its *first* label is anger (index 0) or fear (index 1). That is not a weighting of positive vs. negative labels | Removed in favour of the per-label weighted loss |
| 4 | The TF-IDF model is trained on `X_train_tfidf` (all training rows) with `y_train_split` (a subset), and validated on the test set | Fails at runtime; if it ran, early stopping would tune on the test set | A separate validation split, carved out of the training data |
| 5 | The `predict()` demo is run on `track-a.csv`, i.e. on the training data | Says nothing about generalisation | `predict.py` CLI plus a held-out test set |
| report | The final report gives the LSTM an exact-match ratio of 0.536 | A model that only ever predicts "fear" can at most match texts whose *only* label is fear (≈ 12 % of the test set). The re-run gives 0.117, so the reported number was not subset accuracy. | One `evaluate()` function used for every reported number ([`results/metrics.json`](../results/metrics.json)) |
| report | The report says Porter stemming was applied, but none of the scripts do it | The write-up and the code had drifted apart | Stemming is now a grid-searched option. It helps slightly (see the ablation in [`results/RESULTS.md`](../results/RESULTS.md)) |

## Re-running the submitted LSTM

`LSTMClassifier(faithful=True)` rebuilds the submitted LSTM layer for layer.
On the shared test split its predictions are identical to the majority-label
baseline (macro-F1 0.145, F1 0 for four of the five emotions). This
reproduces the behaviour described in the final report ("the model is heavily
biased towards the dominant class"), and the table above gives the cause.
