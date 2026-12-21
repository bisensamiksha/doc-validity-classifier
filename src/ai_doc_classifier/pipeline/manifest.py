"""Build the manifest: one row per document with label, customer, split and fold."""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from ai_doc_classifier.common.folds import assign_folds, check_no_group_overlap
from ai_doc_classifier.common.images import inspect_image
from ai_doc_classifier.config import Config

log = logging.getLogger(__name__)

KEEP = [
    "file", "folder", "customer_id", "document_id", "label", "reason", "path", "fmt", "width",
    "height", "mode", "bytes", "sha1", "decode_ok", "split",
]  # fmt: skip


def build_manifest(cfg: Config) -> pd.DataFrame:
    data, cols = cfg["data"], cfg["data"]["columns"]
    df = pd.read_excel(cfg.file("data", "labels_xlsx"), sheet_name=data["train_sheet"])
    df = df[df[cols["is_valid"]].notna()].copy()
    df["label"] = (~df[cols["is_valid"]].astype(bool)).astype(int)  # invalid = 1
    renames = {cols["file"]: "file", cols["folder"]: "folder", cols["customer_id"]: "customer_id"}
    renames[cols["document_id"]] = "document_id"
    if cols.get("reason") in df.columns:
        renames[cols["reason"]] = "reason"
    df = df.rename(columns=renames)
    if "reason" not in df.columns:
        df["reason"] = np.nan

    folders = data["folders"]
    dirs = {
        folders["train"]: cfg.file("images", "train_dir"),
        folders["test"]: cfg.file("images", "test_dir"),
    }
    index = {k: {p.stem: p for p in d.iterdir() if p.is_file()} for k, d in dirs.items()}
    df["stem"] = df["file"].str.rsplit(".", n=1).str[0]
    df["path"] = [index[f].get(s) for f, s in zip(df["folder"], df["stem"], strict=True)]
    if df["path"].isna().any():
        raise FileNotFoundError(f"{int(df['path'].isna().sum())} documents have no image")
    info = pd.DataFrame([inspect_image(p) for p in df["path"]], index=df.index)
    df = pd.concat([df, info], axis=1)
    df["path"] = df["path"].map(lambda p: str(p.relative_to(cfg.root)))
    df["split"] = np.where(df["folder"] == folders["test"], "test", "train")
    df = df[df["decode_ok"]]
    return finalize(df[KEEP], cfg)


def finalize(df: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Drop conflicting duplicates and train copies of test files; add folds and a leak flag."""
    n_labels = df.groupby("sha1")["label"].transform("nunique")
    df = df[n_labels == 1]
    test_hashes = set(df.loc[df["split"] == "test", "sha1"])
    df = df[~((df["split"] == "train") & df["sha1"].isin(test_hashes))]
    train = assign_folds(df[df["split"] == "train"], cfg["n_splits"], cfg["seed"])
    check_no_group_overlap(train)
    test = df[df["split"] == "test"].assign(fold=-1)
    out = pd.concat([train, test], ignore_index=True)
    shared = set(train["customer_id"]) & set(test["customer_id"])
    out["customer_in_both"] = out["customer_id"].isin(shared)
    return out


def run(cfg: Config) -> pd.DataFrame:
    m = build_manifest(cfg)
    out = cfg.file("output", "dir")
    out.mkdir(parents=True, exist_ok=True)
    m.to_csv(out / "manifest.csv", index=False)
    log.info(
        "documents per split and label (1 = invalid):\n%s",
        m.groupby(["split", "label"]).size().unstack().to_string(),
    )
    log.info("customers in both splits: %d", m[m.customer_in_both].customer_id.nunique())
    log.info(
        "train documents of those customers: %d",
        int(((m.split == "train") & m.customer_in_both).sum()),
    )
    return m
