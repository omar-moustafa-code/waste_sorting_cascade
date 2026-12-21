"""Figure helpers. Figures are always written to disk, never only shown."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless-safe; works on servers, Colab and CI alike

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import seaborn as sns  # noqa: E402


def save_figure(fig: plt.Figure, path: Path, dpi: int = 200) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_confusion_matrix(cm: np.ndarray, labels: Sequence[str], ax: plt.Axes, title: str,
                          normalize: bool = False, cbar: bool = True,
                          xlabel: str = "Predicted label", ylabel: str = "True label") -> None:
    if normalize:
        with np.errstate(invalid="ignore", divide="ignore"):
            cm = cm / cm.sum(axis=1, keepdims=True)
        sns.heatmap(cm, annot=True, fmt=".1%", cmap="Blues", vmin=0, vmax=1, cbar=cbar,
                    xticklabels=labels, yticklabels=labels, ax=ax)
    else:
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=cbar,
                    xticklabels=labels, yticklabels=labels, ax=ax)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
