import numpy as np
import pytest

from ai_doc_classifier.metrics import (
    bootstrap_ci,
    flag_metrics,
    recall_at_fpr,
    summarize,
    threshold_at_fa,
    threshold_best_balanced,
)


def test_recall_at_fpr_perfect_and_chance():
    y = np.array([0] * 20 + [1] * 5)
    perfect = np.array([0.1] * 20 + [0.9] * 5)
    assert recall_at_fpr(y, perfect, 0.05) == 1.0
    constant = np.full(25, 0.5)
    assert recall_at_fpr(y, constant, 0.05) == 0.0  # ties never beat the false-alarm limit


def test_recall_at_fpr_respects_limit():
    # 4 real docs score 0.1..0.4, forged score 0.35 and 0.9.
    y = np.array([0, 0, 0, 0, 1, 1])
    s = np.array([0.1, 0.2, 0.3, 0.4, 0.35, 0.9])
    # With a limit of 0 false alarms the threshold is above 0.4, so only 0.9 is found.
    assert recall_at_fpr(y, s, 0.0) == 0.5
    # With 25% (1 of 4 real) the threshold falls to 0.35.
    assert recall_at_fpr(y, s, 0.25) == 1.0


def test_summarize_counts():
    y = np.array([0] * 20 + [1] * 5)
    s = np.array([0.1] * 20 + [0.9] * 5)
    out = summarize(y, s)
    assert out["roc_auc"] == 1.0
    assert out["pr_auc"] == pytest.approx(1.0)
    assert out["n_forged"] == 5
    assert out["found_at_5pct"] == 5


def test_bootstrap_ci_is_reproducible_and_ordered():
    rng = np.random.default_rng(0)
    y = np.array([0] * 80 + [1] * 20)
    s = np.concatenate([rng.normal(0, 1, 80), rng.normal(1.5, 1, 20)])
    groups = np.arange(100) // 2
    a = bootstrap_ci(y, s, groups, "roc_auc", n_boot=200, seed=1)
    b = bootstrap_ci(y, s, groups, "roc_auc", n_boot=200, seed=1)
    assert a == b
    assert a[0] <= a[1]


def test_threshold_at_fa_flags_at_most_the_allowed_share_of_valid():
    rng = np.random.default_rng(0)
    y = np.r_[np.zeros(100), np.ones(20)].astype(int)
    s = np.r_[rng.random(100), rng.random(20) + 0.5]
    t = threshold_at_fa(y, s, 0.2)
    assert (s[y == 0] > t).sum() <= 20


def test_best_balanced_threshold_separates_perfect_scores():
    y = np.r_[np.zeros(50), np.ones(50)].astype(int)
    s = np.r_[np.linspace(0, 0.4, 50), np.linspace(0.6, 1, 50)]
    t = threshold_best_balanced(y, s)
    assert 0.35 < t < 0.65


def test_flag_metrics_counts():
    r = flag_metrics(np.array([1, 1, 0, 0]), np.array([1, 0, 1, 0]))
    assert r["found"] == "1/2" and r["false_alarms"] == "1/2" and r["accuracy"] == 0.5
