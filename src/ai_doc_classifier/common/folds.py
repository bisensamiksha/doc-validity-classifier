"""Customer-grouped folds. A customer never appears in two folds."""

from __future__ import annotations

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold


def assign_folds(df: pd.DataFrame, n_splits: int, seed: int) -> pd.DataFrame:
    """Add a `fold` column, stratified by `label` and grouped by `customer_id`."""
    out = df.reset_index(drop=True).copy()
    out["fold"] = -1
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for fold, (_, held_out) in enumerate(splitter.split(out, out["label"], out["customer_id"])):
        out.loc[held_out, "fold"] = fold
    return out


def check_no_group_overlap(df: pd.DataFrame) -> None:
    folds_per_customer = df.groupby("customer_id")["fold"].nunique()
    bad = folds_per_customer[folds_per_customer > 1]
    if len(bad):
        raise ValueError(f"{len(bad)} customer_id values appear in more than one fold")


def drop_conflicting_duplicates(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Drop every row whose file bytes (sha1) appear with more than one label."""
    n_labels = df.groupby("sha1")["label"].transform("nunique")
    return df[n_labels == 1].copy(), df[n_labels > 1].copy()
