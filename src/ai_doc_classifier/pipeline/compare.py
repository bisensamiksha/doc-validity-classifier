"""Step 5: our models against the incumbent check and the type classifier on the test set."""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from ai_doc_classifier.common.constants import INCUMBENT_FALSE_ALARM_RATE
from ai_doc_classifier.config import Config
from ai_doc_classifier.metrics import (
    bootstrap_flag,
    flag_metrics,
    threshold_at_fa,
    threshold_best_balanced,
)
from ai_doc_classifier.pipeline.train import saved_model_name

log = logging.getLogger(__name__)

INCUMBENT = "Incumbent check"
TYPE_CLF = "Type classifier ('unknown' class)"


def table(
    mt: pd.DataFrame, flags: dict[str, np.ndarray], scores: dict[str, np.ndarray]
) -> pd.DataFrame:
    y, groups = mt["label"].to_numpy(), mt["customer_id"].to_numpy()
    rows = []
    for name, f in flags.items():
        r = flag_metrics(y, f)
        ci = bootstrap_flag(y, {name: f}, groups, "balanced_acc")[name]
        rows.append(
            {
                "system": name,
                "accuracy": r["accuracy"],
                "macro_f1": r["macro_f1"],
                "bal_acc": r["balanced_acc"],
                "bal_acc_95%": f"{ci[0]:.2f}-{ci[1]:.2f}",
                "precision_inv": r["precision_invalid"],
                "recall_inv": r["recall_invalid"],
                "found": r["found"],
                "false_alarms": r["false_alarms"],
                "auc": roc_auc_score(y, scores[name]) if name in scores else np.nan,
            }
        )
    return pd.DataFrame(rows)


def run(cfg: Config) -> dict[str, pd.DataFrame]:
    out = cfg.file("output", "dir")
    m = pd.read_csv(out / "manifest.csv")
    mt, tscores, res = pd.read_pickle(out / "test_bundle.pkl")
    ft = np.load(out / "ft_scores.npz")
    te = m[m.split == "test"].reset_index(drop=True)
    assert (te.file.to_numpy() == mt.file.to_numpy()).all()
    fa = INCUMBENT_FALSE_ALARM_RATE

    # fine-tuned DiT: thresholds from the validation fold only
    yv = m.loc[ft["val_idx"], "label"].to_numpy()
    ta, tb = threshold_at_fa(yv, ft["val"], fa), threshold_best_balanced(yv, ft["val"])
    mt["ft"] = ft["test"]
    cands = {
        "ft DiT (same false alarms as incumbent)": ("ft", ta),
        "ft DiT (best balanced acc.)": ("ft", tb),
    }
    # frozen-DiT logistic regression, thresholds from training folds
    name = saved_model_name(cfg)  # the model that `train` saves
    r = res[(res.model == name) & (res.train == "all")].iloc[0]
    mt["frozen"] = tscores[(name, "all")]
    cands["frozen DiT + logreg (same FA)"] = ("frozen", r.thr_a)
    cands["frozen DiT + logreg (best bal.)"] = ("frozen", r.thr_b)

    subsets = {
        "incumbent": ("A. documents answered by the incumbent", mt[mt.incumbent_flag.notna()])
    }
    if "typeclf_flag" in mt:
        both = mt[mt.incumbent_flag.notna() & mt.typeclf_flag.notna()]
        subsets["typeclf"] = (
            "B. documents answered by the incumbent and the type classifier",
            both,
        )

    tables = {}
    for key, (label, sub) in subsets.items():
        sub = sub.reset_index(drop=True)
        flags = {INCUMBENT: sub.incumbent_flag.to_numpy().astype(int)}
        scores = {}
        if key == "typeclf":
            flags[TYPE_CLF] = sub.typeclf_flag.to_numpy().astype(int)
            scores[TYPE_CLF] = sub.typeclf_unknown_prob.to_numpy()
        for name, (col, t) in cands.items():
            flags[name] = (sub[col].to_numpy() > t).astype(int)
            scores[name] = sub[col].to_numpy()
        flags["Always valid"] = np.zeros(len(sub), int)
        tables[key] = table(sub, flags, scores)
        tables[key].to_csv(out / f"compare_{key}.csv", index=False)
        log.info("%s: n=%d, invalid=%d\n%s", label, len(sub), int(sub.label.sum()),
                 tables[key].round(3).to_string(index=False))  # fmt: skip
    aucs = {k: round(roc_auc_score(mt.label, mt[k]), 3) for k in ("ft", "frozen")}
    log.info("Test ROC-AUC (all %d): %s", len(mt), aucs)
    log.info("val thresholds: %.3f %.3f", ta, tb)
    return tables
