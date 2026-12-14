"""Matplotlib figures used in the README and report (consistent, colour-blind-safe style)."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

# Validated categorical order (blue, orange, aqua) and text inks.
SERIES = ("#257de0", "#f47230", "#00b894")
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e6e6e6"
BLUES = LinearSegmentedColormap.from_list(
    "blues", ["#f4f8fe", "#b6d5f8", "#6aabf1", "#257de0", "#1757ac", "#0e3d7e"]
)

plt.rcParams.update(
    {
        "figure.dpi": 110,
        "savefig.dpi": 160,
        "savefig.bbox": "tight",
        "font.size": 10,
        "text.color": TEXT,
        "axes.labelcolor": TEXT_2,
        "axes.edgecolor": GRID,
        "axes.titleweight": "bold",
        "axes.titlesize": 11,
        "axes.titlelocation": "left",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.color": TEXT_2,
        "ytick.color": TEXT_2,
        "legend.frameon": False,
    }
)


def _save(fig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def hbar(values: dict[str, float], title: str, xlabel: str, path: Path,
         fmt: str = "{:.0f}", highlight: str | None = None,
         ci: dict[str, tuple[float, float]] | None = None) -> None:
    """Horizontal bar chart, sorted descending, with direct value labels and optional CIs."""
    items = sorted(values.items(), key=lambda kv: kv[1])
    names, vals = zip(*items, strict=True)
    fig, ax = plt.subplots(figsize=(7, 0.45 * len(names) + 1.0))
    colors = [SERIES[1] if n == highlight else SERIES[0] for n in names]
    ax.barh(names, vals, color=colors, height=0.6)
    if ci:
        err = np.array([[v - ci[n][0], ci[n][1] - v] for n, v in zip(names, vals, strict=True)]).T
        ax.errorbar(vals, range(len(names)), xerr=err, fmt="none", ecolor=TEXT_2,
                    elinewidth=1.2, capsize=3)
    for y, v in enumerate(vals):
        right = ci[names[y]][1] if ci else v
        ax.text(right, y, "  " + fmt.format(v), va="center", color=TEXT, fontsize=9)
    ax.set_xlabel(xlabel)
    ax.set_title(title)
    ax.xaxis.grid(True, color=GRID)
    ax.set_axisbelow(True)
    ax.set_xlim(0, max(vals) * 1.15)
    _save(fig, path)


def grouped_bars(categories: Sequence[str], series: dict[str, Sequence[float]],
                 title: str, ylabel: str, path: Path) -> None:
    """Grouped vertical bars, one group per category and one colour per series (max 3)."""
    n = len(series)
    width = 0.8 / n
    x = np.arange(len(categories))
    fig, ax = plt.subplots(figsize=(8, 4))
    for i, (name, vals) in enumerate(series.items()):
        ax.bar(x + (i - (n - 1) / 2) * width, vals, width * 0.92, label=name, color=SERIES[i])
    ax.set_xticks(x, categories)
    ax.set_ylim(0, 1)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.yaxis.grid(True, color=GRID)
    ax.set_axisbelow(True)
    ax.legend(loc="upper left", bbox_to_anchor=(0, -0.08), ncol=n)
    _save(fig, path)


def heatmap(matrix: np.ndarray, labels: Sequence[str], title: str, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    im = ax.imshow(matrix, cmap=BLUES)
    ax.set_xticks(range(len(labels)), labels, rotation=30, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    vmax = matrix.max()
    for i in range(len(labels)):
        for j in range(len(labels)):
            v = matrix[i, j]
            ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=9,
                    color="white" if v > 0.55 * vmax else TEXT)
    ax.spines[:].set_visible(False)
    ax.set_title(title)
    fig.colorbar(im, ax=ax, shrink=0.8)
    _save(fig, path)


def confusion_grid(cms: dict[str, np.ndarray], title: str, path: Path) -> None:
    """One 2x2 confusion matrix per label, side by side."""
    fig, axes = plt.subplots(1, len(cms), figsize=(3.0 * len(cms), 3.2))
    for ax, (label, cm) in zip(axes, cms.items(), strict=True):
        ax.imshow(cm, cmap=BLUES, vmin=0)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=11,
                        color="white" if cm[i, j] > 0.55 * cm.max() else TEXT)
        ax.set_xticks([0, 1], ["pred 0", "pred 1"])
        ax.set_yticks([0, 1], ["true 0", "true 1"])
        ax.set_title(label, loc="center")
        ax.spines[:].set_visible(False)
    fig.suptitle(title, x=0.01, ha="left", fontweight="bold")
    fig.tight_layout()
    _save(fig, path)


def learning_curves(curves: dict[str, tuple[list[float], list[float]]], path: Path) -> None:
    """Train vs. validation loss for each neural model (small multiples)."""
    fig, axes = plt.subplots(1, len(curves), figsize=(4.2 * len(curves), 3.2))
    axes = np.atleast_1d(axes)
    for ax, (name, (train, val)) in zip(axes, curves.items(), strict=True):
        ep = np.arange(1, len(train) + 1)
        ax.plot(ep, train, color=SERIES[0], lw=2, label="train")
        ax.plot(ep, val, color=SERIES[1], lw=2, label="validation")
        best = int(np.argmin(val))
        ax.scatter([ep[best]], [val[best]], s=40, color=SERIES[1], zorder=3,
                   edgecolor="white", linewidth=2)
        ax.set_title(name)
        ax.set_xlabel("epoch")
        ax.yaxis.grid(True, color=GRID)
    axes[0].set_ylabel("loss")
    axes[0].legend()
    fig.tight_layout()
    _save(fig, path)
