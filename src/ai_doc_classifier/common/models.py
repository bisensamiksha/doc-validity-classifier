"""The two simple classifiers used on frozen features, and out-of-fold scoring."""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler


def signed_log(x):
    return np.sign(x) * np.log1p(np.abs(x))


def make_model(kind: str, seed: int, c: float = 0.1):
    """`logreg`: signed log, scaling, balanced logistic regression. `hgb`: gradient boosting."""
    if kind == "logreg":
        return make_pipeline(
            FunctionTransformer(signed_log),
            StandardScaler(),
            LogisticRegression(C=c, class_weight="balanced", max_iter=3000),
        )
    if kind == "hgb":
        return HistGradientBoostingClassifier(
            class_weight="balanced", max_depth=3, learning_rate=0.05, max_iter=200,
            random_state=seed,
        )  # fmt: skip
    raise ValueError(f"unknown model kind: {kind}")


def out_of_fold(X: np.ndarray, y: np.ndarray, folds: np.ndarray, kind: str, seed: int, c=0.1):
    """Score every document with a model that never saw its fold."""
    score = np.zeros(len(y))
    for f in np.unique(folds):
        test = folds == f
        score[test] = make_model(kind, seed, c).fit(X[~test], y[~test]).predict_proba(X[test])[:, 1]
    return score
