"""Step 0 of the forgery study: build the forged-vs-real manifest with customer-grouped folds."""

from __future__ import annotations

import logging

import pandas as pd

from ai_doc_classifier.common.folds import (
    assign_folds,
    check_no_group_overlap,
    drop_conflicting_duplicates,
)
from ai_doc_classifier.common.images import inspect_image
from ai_doc_classifier.config import Config

log = logging.getLogger(__name__)

KEEP = [
    "file", "folder", "customer_id", "document_id", "label", "reason", "path", "fmt", "width",
    "height", "mode", "bytes", "sha1", "decode_ok",
]  # fmt: skip


def label_from_reason(reason, real: str, forged: list[str]) -> int | None:
    """1 = forged, 0 = real, None = not used (informal, handwritten, missing)."""
    if not isinstance(reason, str):
        return None
    if reason == real:
        return 0
    if reason in forged:
        return 1
    return None


def build_manifest(cfg: Config) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    data, cols = cfg["data"], cfg["data"]["columns"]
    labels = pd.read_excel(cfg.file("data", "labels_xlsx"), sheet_name=data["labels_sheet"])
    reasons = data["reasons"]
    labels["label"] = labels[cols["reason"]].map(
        lambda r: label_from_reason(r, reasons["real"], reasons["forged"])
    )
    labels["reason"] = labels[cols["reason"]]
    used = labels[labels["label"].notna()].copy()
    used["label"] = used["label"].astype(int)
    used = used.rename(
        columns={
            cols["file"]: "file",
            cols["folder"]: "folder",
            cols["customer_id"]: "customer_id",
            cols["document_id"]: "document_id",
        }
    )

    folders = data["folders"]
    dirs = {
        folders["train"]: cfg.file("images", "train_dir"),
        folders["test"]: cfg.file("images", "test_dir"),
    }
    index = {k: {p.stem: p for p in d.iterdir() if p.is_file()} for k, d in dirs.items()}
    used["stem"] = used["file"].str.rsplit(".", n=1).str[0]
    used["path"] = [index[f].get(s) for f, s in zip(used["folder"], used["stem"], strict=True)]
    missing = used["path"].isna().sum()
    if missing:
        raise FileNotFoundError(f"{missing} labelled documents have no image file")

    info = pd.DataFrame([inspect_image(p) for p in used["path"]], index=used.index)
    out = pd.concat([used, info], axis=1)
    out["path"] = out["path"].map(lambda p: str(p.relative_to(cfg.root)))
    out = out[KEEP]
    ok, conflicts = drop_conflicting_duplicates(out[out["decode_ok"]])
    ok = assign_folds(ok, cfg["n_splits"], cfg["seed"])
    check_no_group_overlap(ok)
    return ok, out[~out["decode_ok"]], conflicts


def report(df: pd.DataFrame, bad: pd.DataFrame, conflicts: pd.DataFrame) -> None:
    n_forged = int(df.label.sum())
    log.info("documents used: %d (forged %d, real %d)", len(df), n_forged, len(df) - n_forged)
    log.info("images that failed to decode: %d", len(bad))
    log.info("rows dropped (same file, conflicting labels): %d", len(conflicts))
    log.info("folds (rows = fold, cols = label):\n%s", pd.crosstab(df.fold, df.label).to_string())
    log.info(
        "file format by label (shortcut check):\n%s", pd.crosstab(df.label, df.fmt).to_string()
    )
    df = df.assign(megapixels=df.width * df.height / 1e6, kb=df.bytes / 1024)
    cols = ["width", "height", "megapixels", "kb"]
    log.info(
        "median image and file size by label:\n%s",
        df.groupby("label")[cols].median().round(2).to_string(),
    )
    dup = df[df.duplicated("sha1", keep=False)]
    conflict = dup.groupby("sha1")["label"].nunique().gt(1).sum()
    log.info(
        "exact duplicate files: %d rows, %d groups with conflicting labels", len(dup), conflict
    )
    log.info("forged by folder: %s", df[df.label == 1].folder.value_counts().to_dict())


def run(cfg: Config) -> pd.DataFrame:
    df, bad, conflicts = build_manifest(cfg)
    out = cfg.file("output", "manifest")
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    report(df, bad, conflicts)
    if len(bad):
        log.info("failed files: %s", bad["file"].tolist())
    if len(conflicts):
        log.info("conflicting files: %s", conflicts["file"].tolist())
    log.info("manifest written to %s", out.relative_to(cfg.root))
    return df
