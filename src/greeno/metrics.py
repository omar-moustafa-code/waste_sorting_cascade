"""Evaluation metrics, confidence intervals and paired model comparisons."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy import stats
from statsmodels.stats.contingency_tables import mcnemar

from greeno.config import ALPHA


def classwise_metrics(y_true: np.ndarray, y_pred: np.ndarray,
                      class_names: Sequence[str]) -> dict[str, float]:
    """Accuracy, macro-F1 and per-class precision/recall/F1 from hard predictions.

    Class ``i`` in ``class_names`` corresponds to integer label ``i``.
    """
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    out = {"accuracy": float(np.mean(y_true == y_pred))}
    f1s = []
    for c, name in enumerate(class_names):
        tp = np.sum((y_pred == c) & (y_true == c))
        fp = np.sum((y_pred == c) & (y_true != c))
        fn = np.sum((y_pred != c) & (y_true == c))
        precision = tp / (tp + fp) if tp + fp > 0 else 0.0
        recall = tp / (tp + fn) if tp + fn > 0 else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0
        out[f"{name}_precision"] = float(precision)
        out[f"{name}_recall"] = float(recall)
        out[f"{name}_f1"] = float(f1)
        f1s.append(f1)
    out["macro_f1"] = float(np.mean(f1s))
    return out


def t_interval(values: Sequence[float], alpha: float = ALPHA) -> tuple[float, float, float]:
    """Plain Student-t interval ``mean +/- t * sd / sqrt(n)``."""
    x = np.asarray(values, dtype=float)
    mean = x.mean()
    half = stats.t.ppf(1 - alpha / 2, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return mean, mean - half, mean + half


def corrected_resampled_t_interval(values: Sequence[float], n_train: float, n_test: float,
                                   alpha: float = ALPHA) -> tuple[float, float, float]:
    """Nadeau & Bengio (2003) corrected resampled t-interval.

    A plain ``mean +/- t * SE`` over repeated-CV folds is too narrow because the
    folds share training data; the variance is inflated by ``n_test / n_train``.
    """
    x = np.asarray(values, dtype=float)
    j = len(x)
    mean, var = x.mean(), x.var(ddof=1)
    se = np.sqrt((1.0 / j + n_test / n_train) * var)
    t = stats.t.ppf(1 - alpha / 2, j - 1)
    return mean, mean - t * se, mean + t * se


def format_interval(mean: float, low: float, high: float, digits: int = 3) -> str:
    return f"{mean:.{digits}f} [{low:.{digits}f}, {high:.{digits}f}]"


def percentile_interval(samples: np.ndarray, alpha: float = ALPHA, axis: int = 0):
    """Two-sided percentile bootstrap interval."""
    return np.percentile(samples, [100 * alpha / 2, 100 * (1 - alpha / 2)], axis=axis)


def two_sided_bootstrap_p(diff: np.ndarray) -> float:
    """Two-sided bootstrap p-value for ``H0: difference = 0``."""
    diff = np.asarray(diff)
    return float(min(1.0, 2 * min((diff <= 0).mean(), (diff >= 0).mean())))


def mcnemar_exact(correct_a: np.ndarray, correct_b: np.ndarray) -> dict[str, float]:
    """Exact McNemar test on two models' per-sample correctness vectors."""
    a, b = np.asarray(correct_a, bool), np.asarray(correct_b, bool)
    a_only = int(np.sum(a & ~b))
    b_only = int(np.sum(~a & b))
    table = [[int(np.sum(a & b)), a_only], [b_only, int(np.sum(~a & ~b))]]
    return {"A_only_correct": a_only, "B_only_correct": b_only,
            "p": float(mcnemar(table, exact=True).pvalue)}
