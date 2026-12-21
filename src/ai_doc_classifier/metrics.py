"""Metrics. Rates always come with counts. Invalid (or forged) is the positive class."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    roc_auc_score,
)

from ai_doc_classifier.common.constants import INCUMBENT_FALSE_ALARM_RATE


def recall_at_fpr(y: np.ndarray, score: np.ndarray, max_fpr: float) -> float:
    """Recall on forged documents when at most `max_fpr` of real documents are flagged.

    The threshold sits just above the score of the real document that would break the limit,
    so ties never push the false-alarm rate over the limit.
    """
    y = np.asarray(y)
    score = np.asarray(score, dtype=float)
    real = np.sort(score[y == 0])[::-1]  # high to low
    allowed = int(np.floor(max_fpr * len(real)))
    if allowed >= len(real):
        return 1.0
    threshold = real[allowed]  # first real score that must stay below the threshold
    return float(np.mean(score[y == 1] > threshold))


def summarize(y: np.ndarray, score: np.ndarray) -> dict:
    y = np.asarray(y)
    n_forged = int((y == 1).sum())
    out = {
        "n": len(y),
        "n_forged": n_forged,
        "roc_auc": float(roc_auc_score(y, score)),
        "pr_auc": float(average_precision_score(y, score)),
    }
    for name, fpr in (("5pct", 0.05), ("21pct", INCUMBENT_FALSE_ALARM_RATE)):
        r = recall_at_fpr(y, score, fpr)
        out[f"recall_at_{name}"] = r
        out[f"found_at_{name}"] = int(round(r * n_forged))
    return out


def bootstrap_ci(
    y: np.ndarray,
    score: np.ndarray,
    groups: np.ndarray,
    metric: str,
    n_boot: int = 1000,
    seed: int = 42,
) -> tuple[float, float]:
    """95% range of a metric when whole customers are resampled."""
    y, score, groups = np.asarray(y), np.asarray(score), np.asarray(groups)
    rng = np.random.default_rng(seed)
    ids = np.unique(groups)
    rows = {g: np.flatnonzero(groups == g) for g in ids}
    values = []
    for _ in range(n_boot):
        picked = rng.choice(ids, size=len(ids), replace=True)
        idx = np.concatenate([rows[g] for g in picked])
        if y[idx].min() == y[idx].max():
            continue
        values.append(summarize(y[idx], score[idx])[metric])
    lo, hi = np.percentile(values, [2.5, 97.5])
    return float(lo), float(hi)


# ---------- valid or invalid: thresholds and flag metrics ----------
def threshold_at_fa(y: np.ndarray, score: np.ndarray, fa: float) -> float:
    """Score above which we flag. At most `fa` of the valid (y=0) documents are flagged."""
    valid = np.sort(score[y == 0])[::-1]
    return float(valid[int(np.floor(fa * len(valid)))])


def threshold_best_balanced(y: np.ndarray, score: np.ndarray) -> float:
    best, best_t = -1.0, 0.5
    for t in np.unique(np.quantile(score, np.linspace(0.02, 0.98, 97))):
        b = balanced_accuracy_score(y, score > t)
        if b > best:
            best, best_t = b, float(t)
    return best_t


def flag_metrics(y: np.ndarray, flag: np.ndarray) -> dict:
    y, flag = np.asarray(y).astype(int), np.asarray(flag).astype(int)
    tp = int(((y == 1) & (flag == 1)).sum())
    fp = int(((y == 0) & (flag == 1)).sum())
    return {
        "accuracy": float((y == flag).mean()),
        "macro_f1": float(f1_score(y, flag, average="macro")),
        "balanced_acc": float(balanced_accuracy_score(y, flag)),
        "precision_invalid": tp / (tp + fp) if tp + fp else float("nan"),
        "recall_invalid": tp / max(int((y == 1).sum()), 1),
        "false_alarm": fp / max(int((y == 0).sum()), 1),
        "found": f"{tp}/{int((y == 1).sum())}",
        "false_alarms": f"{fp}/{int((y == 0).sum())}",
    }


def bootstrap_flag(y, flags: dict, groups, metric: str, n_boot: int = 500, seed: int = 42):
    """95% range per system for one metric, resampling whole customers."""
    rng = np.random.default_rng(seed)
    ids = np.unique(groups)
    rows = {g: np.flatnonzero(groups == g) for g in ids}
    vals = {k: [] for k in flags}
    for _ in range(n_boot):
        idx = np.concatenate([rows[g] for g in rng.choice(ids, len(ids), replace=True)])
        if y[idx].min() == y[idx].max():
            continue
        for k, f in flags.items():
            vals[k].append(flag_metrics(y[idx], f[idx])[metric])
    return {k: tuple(np.nanpercentile(v, [2.5, 97.5])) for k, v in vals.items()}
