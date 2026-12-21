"""Step 3: cross-validation on training documents and scores on the test documents."""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from ai_doc_classifier.common.constants import INCUMBENT_FALSE_ALARM_RATE
from ai_doc_classifier.common.models import make_model, out_of_fold
from ai_doc_classifier.config import Config
from ai_doc_classifier.features import META
from ai_doc_classifier.metrics import threshold_at_fa, threshold_best_balanced

log = logging.getLogger(__name__)

RUNS = [
    ("meta", "hgb"),
    ("forensic", "hgb"),
    ("forensic", "logreg"),
    ("dit", "logreg"),
    ("forensic+dit", "logreg"),
]


def build_test_table(cfg: Config, m: pd.DataFrame) -> pd.DataFrame:
    """Test documents with the incumbent's answer and, if configured, the type classifier's."""
    cols = cfg["data"]["columns"]
    te = (m["split"] == "test").to_numpy()
    sheet = pd.read_excel(cfg.file("data", "labels_xlsx"), sheet_name=cfg["data"]["test_sheet"])
    inc = sheet[[cols["file"], cols["incumbent_is_valid"]]].rename(
        columns={cols["file"]: "file", cols["incumbent_is_valid"]: "incumbent_is_valid"}
    )
    mt = m[te][["file", "customer_id", "label"]].merge(inc, on="file", how="left")
    mt["incumbent_flag"] = (mt["incumbent_is_valid"] == 0).astype(float)
    mt.loc[mt["incumbent_is_valid"].isna(), "incumbent_flag"] = np.nan

    tc = cfg.get("type_classifier")
    if tc:
        pred = pd.read_csv(cfg.file("type_classifier", "csv")).rename(
            columns={tc["file_column"]: "file", tc["class_column"]: "typeclf_class",
                     tc["unknown_prob_column"]: "typeclf_unknown_prob"}
        )  # fmt: skip
        mt = mt.merge(
            pred[["file", "typeclf_class", "typeclf_unknown_prob"]], on="file", how="left"
        )
        mt["typeclf_flag"] = (mt["typeclf_class"] == tc["unknown_class"]).astype(float)
        mt.loc[mt["typeclf_class"].isna(), "typeclf_flag"] = np.nan
    return mt


def run(cfg: Config) -> pd.DataFrame:
    out = cfg.file("output", "dir")
    m = pd.read_csv(out / "manifest.csv")
    tab = pd.read_csv(out / "tabular.csv")
    dit = np.load(out / "dit.npy")
    forensic = [c for c in tab.columns if c not in META]
    sets = {
        "meta": tab[META].to_numpy(),
        "forensic": tab[forensic].to_numpy(),
        "dit": dit,
        "forensic+dit": np.hstack([tab[forensic].to_numpy(), dit]),
    }
    seed = cfg["seed"]
    c_grid = [float(x) for x in cfg.get("evaluate", {}).get("c_grid", [0.1, 1.0])]
    tr, te = (m["split"] == "train").to_numpy(), (m["split"] == "test").to_numpy()
    clean = tr & ~m["customer_in_both"].to_numpy()
    y, folds = m["label"].to_numpy(), m["fold"].to_numpy()
    mt = build_test_table(cfg, m)

    rows, test_scores = [], {}
    for feat, kind in RUNS:
        X = sets[feat]
        for c in c_grid if kind == "logreg" else [0.1]:
            name = f"{feat}/{kind}" + (f" C={c}" if kind == "logreg" else "")
            o = out_of_fold(X[tr], y[tr], folds[tr], kind, seed, c)
            cv_auc = roc_auc_score(y[tr], o)
            thr_a = threshold_at_fa(y[tr], o, INCUMBENT_FALSE_ALARM_RATE)
            thr_b = threshold_best_balanced(y[tr], o)
            for variant, mask in (("all", tr), ("clean", clean)):
                model = make_model(kind, seed, c).fit(X[mask], y[mask])
                s = model.predict_proba(X[te])[:, 1]
                test_scores[(name, variant)] = s
                rows.append(
                    {
                        "model": name,
                        "train": variant,
                        "cv_auc": cv_auc,
                        "test_auc": roc_auc_score(y[te], s),
                        "thr_a": thr_a,
                        "thr_b": thr_b,
                    }
                )
            log.info("%-28s cv_auc=%.3f", name, cv_auc)
    res = pd.DataFrame(rows)
    res.to_csv(out / "results.csv", index=False)
    pd.to_pickle((mt, test_scores, res), out / "test_bundle.pkl")
    log.info("\n%s", res.round(3).to_string(index=False))
    return res
