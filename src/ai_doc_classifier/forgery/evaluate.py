"""Step 1 of the forgery study: grouped cross-validation of simple models on feature sets."""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from ai_doc_classifier.common.constants import INCUMBENT_FALSE_ALARM_RATE
from ai_doc_classifier.common.folds import assign_folds
from ai_doc_classifier.common.models import out_of_fold
from ai_doc_classifier.config import Config
from ai_doc_classifier.features import META
from ai_doc_classifier.metrics import bootstrap_ci, recall_at_fpr, summarize

log = logging.getLogger(__name__)

RUNS = [
    ("meta", "logreg"), ("meta", "hgb"),
    ("forensic", "logreg"), ("forensic", "hgb"),
    ("dit", "logreg"),
    ("forensic+dit", "logreg"),
    ("tiles", "logreg"), ("tiles", "hgb"), ("tiles+meta", "hgb"),
    ("tiledit", "logreg"), ("tiles+tiledit", "logreg"),
    ("tiles+meta+dit+tiledit", "logreg"),
]  # fmt: skip


def load(cfg: Config):
    """Return the output folder, the manifest and every feature set that exists on disk."""
    manifest_file = cfg.file("output", "manifest")
    out_dir = manifest_file.parent
    manifest = pd.read_csv(manifest_file)
    tab = pd.read_csv(out_dir / "tabular_features.csv")
    dit = np.load(out_dir / "dit_embeddings.npy")
    forensic_cols = [c for c in tab.columns if c not in META]
    sets = {}
    tile_csv, tile_npy = out_dir / "tile_features.csv", out_dir / "tile_dit.npy"
    if tile_csv.exists():
        tiles = pd.read_csv(tile_csv).to_numpy()
        sets["tiles"] = tiles
        sets["tiles+meta"] = np.hstack([tiles, tab[META].to_numpy()])
        if tile_npy.exists():
            td = np.load(tile_npy)
            sets["tiledit"] = td
            sets["tiles+tiledit"] = np.hstack([tiles, td])
            sets["tiles+meta+dit+tiledit"] = np.hstack([tiles, tab[META].to_numpy(), dit, td])
    sets |= {
        "meta": tab[META].to_numpy(),
        "forensic": tab[forensic_cols].to_numpy(),
        "dit": dit,
        "forensic+dit": np.hstack([tab[forensic_cols].to_numpy(), dit]),
    }
    return out_dir, manifest, sets


def incumbent_side_table(cfg: Config, manifest: pd.DataFrame, score: np.ndarray) -> None:
    cols = cfg["data"]["columns"]
    comp = pd.read_excel(
        cfg.file("data", "labels_xlsx"), sheet_name=cfg["data"]["comparison_sheet"]
    )
    comp = comp[[cols["file"], cols["incumbent_is_valid"]]].dropna()
    comp = comp.rename(
        columns={cols["file"]: "file", cols["incumbent_is_valid"]: "incumbent_is_valid"}
    )
    m = manifest.assign(score=score).merge(comp, on="file")
    m = m[m.folder == cfg["data"]["folders"]["test"]]
    y_all = manifest["label"].to_numpy()
    real_scores = np.sort(score[y_all == 0])[::-1]
    thr = real_scores[int(np.floor(INCUMBENT_FALSE_ALARM_RATE * len(real_scores)))]
    ours = m.score > thr
    inc = m.incumbent_is_valid == 0  # the incumbent says "not valid" = it flags the document
    rows = []
    for name, flag in (("our model", ours), ("incumbent", inc)):
        f, r = flag[m.label == 1], flag[m.label == 0]
        rows.append({"who": name, "forged found": f"{int(f.sum())}/{len(f)}",
                     "real flagged": f"{int(r.sum())}/{len(r)}"})  # fmt: skip
    log.info("Side comparison on test-folder documents that the incumbent answered:\n%s",
             pd.DataFrame(rows).to_string(index=False))  # fmt: skip
    log.info("(The incumbent flags real documents as not valid. It was not built to find forgery.)")


def run(cfg: Config) -> pd.DataFrame:
    out_dir, manifest, sets = load(cfg)
    y = manifest["label"].to_numpy()
    groups = manifest["customer_id"].to_numpy()
    folds = manifest["fold"].to_numpy()
    seed = cfg["seed"]

    rows, scores = [], {}
    for feat, kind in [r for r in RUNS if r[0] in sets]:
        name = f"{feat}/{kind}"
        s = out_of_fold(sets[feat], y, folds, kind, seed)
        scores[name] = s
        res = summarize(y, s)
        lo, hi = bootstrap_ci(y, s, groups, "roc_auc", n_boot=500, seed=seed)
        rows.append({
            "run": name,
            "ROC-AUC": f"{res['roc_auc']:.3f} ({lo:.2f}-{hi:.2f})",
            "PR-AUC": f"{res['pr_auc']:.3f}",
            "recall@5%FA": f"{res['found_at_5pct']}/{res['n_forged']}",
            "recall@21%FA": f"{res['found_at_21pct']}/{res['n_forged']}",
        })  # fmt: skip
        log.info("%s", rows[-1])
        pd.DataFrame({"file": manifest.file, "label": y, "score": s}).to_csv(
            out_dir / f"oof_{name.replace('/', '_')}.csv", index=False
        )
    table = pd.DataFrame(rows)
    log.info("Pooled out-of-fold results (chance: ROC-AUC 0.5):\n%s", table.to_string(index=False))
    table.to_csv(out_dir / "results_step1.csv", index=False)

    best = max(scores, key=lambda n: summarize(y, scores[n])["pr_auc"])
    log.info("best run by PR-AUC: %s", best)
    if cfg["data"].get("comparison_sheet"):
        incumbent_side_table(cfg, manifest, scores[best])

    feat, kind = best.split("/")
    log.info("Seed check (different fold splits):")
    vals = []
    for sd in cfg.get("seed_check", {}).get("seeds", [42, 43, 44]):
        df = assign_folds(manifest.drop(columns="fold"), cfg["n_splits"], sd)
        s = out_of_fold(sets[feat], df["label"].to_numpy(), df["fold"].to_numpy(), kind, sd)
        r = summarize(df["label"].to_numpy(), s)
        r["recall21"] = recall_at_fpr(df["label"].to_numpy(), s, INCUMBENT_FALSE_ALARM_RATE)
        vals.append(r)
        log.info("  seed %d: ROC-AUC %.3f, PR-AUC %.3f, found at 21%% FA %d/%d",
                 sd, r["roc_auc"], r["pr_auc"], r["found_at_21pct"], r["n_forged"])  # fmt: skip
    log.info("  ROC-AUC mean %.3f +/- %.3f", np.mean([v["roc_auc"] for v in vals]),
             np.std([v["roc_auc"] for v in vals]))  # fmt: skip
    return table
