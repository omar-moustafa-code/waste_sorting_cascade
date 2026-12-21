import numpy as np
import pytest

from greeno.metrics import (
    classwise_metrics,
    corrected_resampled_t_interval,
    mcnemar_exact,
    t_interval,
    two_sided_bootstrap_p,
)


def test_classwise_metrics_perfect_prediction():
    y = np.array([0, 1, 1, 0])
    m = classwise_metrics(y, y, ["a", "b"])
    assert m["accuracy"] == 1.0
    assert m["macro_f1"] == 1.0
    assert m["a_precision"] == m["b_recall"] == 1.0


def test_classwise_metrics_matches_sklearn():
    from sklearn.metrics import f1_score, precision_recall_fscore_support

    rng = np.random.default_rng(0)
    y, p = rng.integers(0, 2, 200), rng.integers(0, 2, 200)
    m = classwise_metrics(y, p, ["a", "b"])
    prec, rec, f1, _ = precision_recall_fscore_support(y, p, labels=[0, 1], zero_division=0)
    assert m["a_precision"] == pytest.approx(prec[0])
    assert m["b_recall"] == pytest.approx(rec[1])
    assert m["macro_f1"] == pytest.approx(f1_score(y, p, average="macro"))


def test_corrected_interval_is_wider_than_plain():
    vals = [0.90, 0.92, 0.91, 0.93, 0.89, 0.90, 0.92, 0.94, 0.91, 0.90]
    mean, lo, hi = t_interval(vals)
    cmean, clo, chi = corrected_resampled_t_interval(vals, n_train=800, n_test=200)
    assert mean == pytest.approx(cmean)
    assert clo < lo and chi > hi


def test_bootstrap_p_value_bounds():
    assert two_sided_bootstrap_p(np.ones(100)) == 0.0
    assert two_sided_bootstrap_p(np.r_[np.ones(50), -np.ones(50)]) == 1.0


def test_mcnemar_counts():
    a = np.array([1, 1, 0, 0, 1], bool)
    b = np.array([1, 0, 1, 0, 0], bool)
    res = mcnemar_exact(a, b)
    assert res["A_only_correct"] == 2
    assert res["B_only_correct"] == 1
    assert 0.0 <= res["p"] <= 1.0
