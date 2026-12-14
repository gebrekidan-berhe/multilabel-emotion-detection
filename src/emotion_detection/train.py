"""Train and evaluate every model on the same split, then write results and figures.

Usage::

    python -m emotion_detection.train               # all models (needs TensorFlow)
    python -m emotion_detection.train --skip-neural # classical models only
    python -m emotion_detection.train --quick       # short neural runs (smoke test / CI)

Outputs
-------
results/metrics.json      aggregate + per-label metrics for every model
results/RESULTS.md        the same as Markdown tables
results/error_analysis.md misclassified test examples of the recommended model
reports/figures/*.png     comparison, per-label F1, confusion matrices, learning curves
artifacts/                saved models: recommended LR pipeline and the TF-IDF MLP
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import multilabel_confusion_matrix
from sklearn.model_selection import train_test_split

from emotion_detection import plots
from emotion_detection.config import (
    ARTIFACTS_DIR,
    DATA_PATH,
    FIGURES_DIR,
    LABELS,
    RESULTS_DIR,
    SEED,
    VAL_SIZE,
)
from emotion_detection.data import deduplicate, label_matrix, load_dataset, train_test
from emotion_detection.metrics import bootstrap_ci, evaluate, per_label
from emotion_detection.models import baselines

DISPLAY = {
    "majority": "Majority label (always 'fear')",
    "bow_nb": "BoW + Naive Bayes",
    "tfidf_nb": "TF-IDF + Naive Bayes",
    "tfidf_svm": "TF-IDF + Linear SVM",
    "tfidf_logreg": "TF-IDF + Logistic Regression (recommended)",
    "lstm_submitted": "LSTM (as submitted)",
    "bilstm_improved": "BiLSTM (masked, weighted loss)",
    "tfidf_mlp": "TF-IDF + MLP (submitted, repaired)",
}
# The three best models are statistically tied on macro-F1; the simplest one
# (also best on exact match / Hamming loss, no TensorFlow needed) is recommended.
FINAL = "tfidf_logreg"


def short(key: str) -> str:
    return DISPLAY[key].replace(" (recommended)", "")


def _fmt(x: float) -> str:
    return f"{x:.3f}"


def preprocessing_ablation(search) -> list[dict]:
    """Best 5-fold CV macro-F1 (training split only) for each preprocessing variant."""
    cv = pd.DataFrame(search.cv_results_)
    rows = []
    for (sw, stem), grp in cv.groupby(["param_clean__remove_stopwords", "param_clean__stem"]):
        best = grp.loc[grp["mean_test_score"].idxmax()]
        rows.append({"remove_stopwords": bool(sw), "stem": bool(stem),
                     "cv_macro_f1": round(float(best["mean_test_score"]), 4),
                     "cv_std": round(float(best["std_test_score"]), 4)})
    return sorted(rows, key=lambda r: -r["cv_macro_f1"])


def write_markdown(results: dict, path: Path, ablation: list[dict] | None = None) -> None:
    order = sorted(results, key=lambda k: results[k]["metrics"]["macro_f1"], reverse=True)
    lines = [
        "# Results",
        "",
        "Held-out test set (20 %, seed 42). Macro-F1 is the official SemEval-2025 "
        "Task 11 metric; the 95 % confidence interval comes from 1,000 bootstrap "
        "resamples of the test texts. Hamming loss: lower is better; everything else: "
        "higher is better.",
        "",
        "| Model | Macro-F1 | 95 % CI | Micro-F1 | Samples-F1 | Jaccard | Exact match "
        "| Hamming loss |",
        "|---|---:|:---:|---:|---:|---:|---:|---:|",
    ]
    for k in order:
        m = results[k]["metrics"]
        lines.append(
            f"| {DISPLAY[k]} | **{_fmt(m['macro_f1'])}** | "
            f"{results[k]['macro_f1_95ci'][0]:.2f}–{results[k]['macro_f1_95ci'][1]:.2f} | "
            f"{_fmt(m['micro_f1'])} | "
            f"{_fmt(m['samples_f1'])} | {_fmt(m['jaccard_samples'])} | "
            f"{_fmt(m['exact_match'])} | {_fmt(m['hamming_loss'])} |"
        )
    lines += ["", "## Per-label F1", "", "| Model | " + " | ".join(LABELS) + " |",
              "|---|" + "---:|" * len(LABELS)]
    for k in order:
        pl = results[k]["per_label"]
        lines.append(f"| {DISPLAY[k]} | " + " | ".join(_fmt(pl[lab]["f1"]) for lab in LABELS)
                     + " |")
    final = results.get(FINAL)
    if final:
        thresholds = final.get("thresholds", [0.5] * len(LABELS))
        lines += ["", f"## Recommended model — {short(FINAL)}", "",
                  "| Emotion | Precision | Recall | F1 | Support | Threshold |",
                  "|---|---:|---:|---:|---:|---:|"]
        for i, lab in enumerate(LABELS):
            r = final["per_label"][lab]
            lines.append(f"| {lab} | {_fmt(r['precision'])} | {_fmt(r['recall'])} | "
                         f"{_fmt(r['f1'])} | {r['support']} | {thresholds[i]:.2f} |")
    if ablation:
        lines += ["", "## Preprocessing ablation (TF-IDF + Logistic Regression)", "",
                  "Best mean macro-F1 over 5-fold cross-validation on the *training* split "
                  "(the test set is not used for this choice).", "",
                  "| Stop-word removal | Porter stemming | CV macro-F1 | ± std |",
                  "|---|---|---:|---:|"]
        for r in ablation:
            lines.append(f"| {'yes' if r['remove_stopwords'] else 'no'} | "
                         f"{'yes' if r['stem'] else 'no'} | {r['cv_macro_f1']:.3f} | "
                         f"{r['cv_std']:.3f} |")
    path.write_text("\n".join(lines) + "\n")


def write_error_analysis(test: pd.DataFrame, y_true, y_pred, path: Path, n: int = 12) -> None:
    def names(row):
        return ", ".join(lab for lab, v in zip(LABELS, row, strict=True) if v) or "—"

    wrong = np.where((y_true != y_pred).any(axis=1))[0]
    rng = np.random.default_rng(SEED)
    pick = rng.choice(wrong, size=min(n, len(wrong)), replace=False)
    fp = ((y_pred == 1) & (y_true == 0)).sum(axis=0)
    fn = ((y_pred == 0) & (y_true == 1)).sum(axis=0)
    lines = [
        f"# Error analysis — {short(FINAL)}",
        "",
        f"{len(wrong)} of {len(y_true)} test texts ({len(wrong) / len(y_true):.0%}) have at "
        "least one wrong label.",
        "",
        "| Emotion | False positives | False negatives |",
        "|---|---:|---:|",
        *[f"| {lab} | {fp[i]} | {fn[i]} |" for i, lab in enumerate(LABELS)],
        "",
        "## Random sample of misclassified texts",
        "",
        "| Text | Gold | Predicted |",
        "|---|---|---|",
    ]
    for i in sorted(pick):
        text = test["text"].iloc[i].replace("|", "\\|")
        lines.append(f"| {text} | {names(y_true[i])} | {names(y_pred[i])} |")
    path.write_text("\n".join(lines) + "\n")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Train and evaluate all models.")
    ap.add_argument("--data", type=Path, default=DATA_PATH)
    ap.add_argument("--results", type=Path, default=RESULTS_DIR)
    ap.add_argument("--figures", type=Path, default=FIGURES_DIR)
    ap.add_argument("--artifacts", type=Path, default=ARTIFACTS_DIR)
    ap.add_argument("--skip-neural", action="store_true", help="classical models only")
    ap.add_argument("--quick", action="store_true", help="3 epochs per neural model")
    args = ap.parse_args(argv)

    df = deduplicate(load_dataset(args.data))
    train, test = train_test(df)
    y_train, y_test = label_matrix(train), label_matrix(test)
    print(f"{len(df)} unique texts -> train {len(train)} / test {len(test)}")

    results: dict[str, dict] = {}
    predictions: dict[str, np.ndarray] = {}

    def record(key: str, y_pred: np.ndarray, seconds: float, **extra) -> None:
        predictions[key] = y_pred
        results[key] = {"name": DISPLAY[key], "metrics": evaluate(y_test, y_pred),
                        "macro_f1_95ci": bootstrap_ci(y_test, y_pred),
                        "per_label": per_label(y_test, y_pred),
                        "train_seconds": round(seconds, 1), **extra}
        m = results[key]["metrics"]
        print(f"  {DISPLAY[key]:<42} macro-F1 {m['macro_f1']:.3f}  "
              f"exact {m['exact_match']:.3f}  ({seconds:.0f}s)")

    # ---- classical models (fit on the full training split) -------------------
    classical = {
        "majority": baselines.MajorityLabelBaseline(),
        "bow_nb": baselines.bow_naive_bayes(),
        "tfidf_nb": baselines.tfidf_naive_bayes(),
        "tfidf_svm": baselines.tfidf_linear_svm(),
        "tfidf_logreg": baselines.tfidf_logreg(tune=True),
    }
    for key, model in classical.items():
        t0 = time.time()
        model.fit(train["text"].tolist(), y_train)
        extra = {"best_params": model.best_params_} if hasattr(model, "best_params_") else {}
        record(key, model.predict(test["text"].tolist()), time.time() - t0, **extra)
    args.artifacts.mkdir(parents=True, exist_ok=True)
    joblib.dump(classical["tfidf_logreg"].best_estimator_, args.artifacts / "tfidf_logreg.joblib")
    ablation = preprocessing_ablation(classical["tfidf_logreg"])

    # ---- neural models (validation split carved out of train) ----------------
    curves = {}
    if not args.skip_neural:
        from emotion_detection.models.neural import LSTMClassifier, TfidfMLPClassifier

        tr, val = train_test_split(train, test_size=VAL_SIZE, random_state=SEED)
        epochs = {"epochs": 3} if args.quick else {}
        neural = {
            "lstm_submitted": LSTMClassifier(faithful=True, **epochs),
            "bilstm_improved": LSTMClassifier(faithful=False, **epochs),
            "tfidf_mlp": TfidfMLPClassifier(**epochs),
        }
        for key, model in neural.items():
            t0 = time.time()
            model.fit(tr["text"].tolist(), label_matrix(tr), val["text"].tolist(),
                      label_matrix(val))
            prob = model.predict_proba(test["text"].tolist())
            record(key, (prob >= model.thresholds_).astype(int), time.time() - t0,
                   thresholds=[round(float(t), 2) for t in model.thresholds_],
                   metrics_at_threshold_0_5=evaluate(y_test, (prob >= 0.5).astype(int)),
                   epochs_trained=len(model.history_.loss))
            curves[DISPLAY[key]] = (model.history_.loss, model.history_.val_loss)
        neural["tfidf_mlp"].save(args.artifacts / "tfidf_mlp")

    # ---- write outputs -------------------------------------------------------
    args.results.mkdir(parents=True, exist_ok=True)
    meta = {"n_unique_texts": len(df), "n_train": len(train), "n_test": len(test), "seed": SEED,
            "quick": args.quick}
    (args.results / "metrics.json").write_text(
        json.dumps({"setup": meta, "models": results, "preprocessing_ablation": ablation},
                   indent=2, default=str))
    write_markdown(results, args.results / "RESULTS.md", ablation)

    fig = args.figures
    plots.hbar({DISPLAY[k]: v["metrics"]["macro_f1"] for k, v in results.items()},
               "Macro-F1 on the held-out test set (bars: 95 % bootstrap CI)",
               "macro-F1 (official SemEval metric)",
               fig / "model_comparison.png", fmt="{:.3f}",
               highlight=DISPLAY[FINAL] if FINAL in results else None,
               ci={DISPLAY[k]: v["macro_f1_95ci"] for k, v in results.items()})
    compare = [k for k in ("tfidf_mlp", "tfidf_logreg", "bilstm_improved") if k in results]
    plots.grouped_bars(LABELS, {DISPLAY[k]: [results[k]["per_label"][lab]["f1"] for lab in LABELS]
                                for k in compare},
                       "F1 per emotion", "F1", fig / "per_label_f1.png")
    cms = multilabel_confusion_matrix(y_test, predictions[FINAL])
    plots.confusion_grid(dict(zip(LABELS, cms, strict=True)),
                         f"Confusion matrices — {short(FINAL)}", fig / "confusion_matrices.png")
    if curves:
        plots.learning_curves(curves, fig / "learning_curves.png")
    write_error_analysis(test, y_test, predictions[FINAL], args.results / "error_analysis.md")
    print(f"\nWrote {args.results}/metrics.json, RESULTS.md, error_analysis.md and figures.")


if __name__ == "__main__":
    main()
