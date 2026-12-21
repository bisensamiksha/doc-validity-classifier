"""Step 6: train the model that `predict` uses: frozen DiT features and logistic regression."""

from __future__ import annotations

import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from ai_doc_classifier.common.constants import DIT_MODEL_ID, INCUMBENT_FALSE_ALARM_RATE
from ai_doc_classifier.common.models import make_model, out_of_fold
from ai_doc_classifier.config import Config
from ai_doc_classifier.metrics import threshold_at_fa, threshold_best_balanced

log = logging.getLogger(__name__)

DEFAULT_C = 0.1  # the value chosen in the evaluate step
DEFAULT_C_GRID = [0.1, 1.0]


def saved_model_c(cfg: Config) -> float:
    """The regularisation of the saved model. It must be one of the values `evaluate` tried."""
    c = float(cfg.get("train", {}).get("c", DEFAULT_C))
    grid = [float(x) for x in cfg.get("evaluate", {}).get("c_grid", DEFAULT_C_GRID)]
    if c not in grid:
        raise ValueError(f"train.c = {c} is not in evaluate.c_grid = {grid}")
    return c


def saved_model_name(cfg: Config) -> str:
    """Name of the `evaluate` run that matches the saved model."""
    return f"dit/logreg C={saved_model_c(cfg)}"


def run(cfg: Config) -> Path:
    """Fit on all training documents. Set both thresholds from out-of-fold scores on them."""
    out = cfg.file("output", "dir")
    m = pd.read_csv(out / "manifest.csv")
    dit = np.load(out / "dit.npy")
    tr = (m["split"] == "train").to_numpy()
    y, folds, seed = m["label"].to_numpy(), m["fold"].to_numpy(), cfg["seed"]
    c = saved_model_c(cfg)

    oof = out_of_fold(dit[tr], y[tr], folds[tr], "logreg", seed, c)
    thresholds = {
        "balanced": threshold_best_balanced(y[tr], oof),
        "match_incumbent": threshold_at_fa(y[tr], oof, INCUMBENT_FALSE_ALARM_RATE),
    }
    model = make_model("logreg", seed, c).fit(dit[tr], y[tr])
    bundle = {
        "model": model,
        "thresholds": thresholds,
        "dit_model_id": DIT_MODEL_ID,
        "seed": seed,
        "c": c,
        "n_train": int(tr.sum()),
        "data_version": cfg.get("data_version", ""),
    }
    path = cfg.file("model", "file")
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path)
    log.info("saved %s (thresholds %s)", path, {k: round(v, 3) for k, v in thresholds.items()})
    return path
