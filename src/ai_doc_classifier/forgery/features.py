"""Step 1 of the forgery study: tabular features and DiT embeddings for every document."""

from __future__ import annotations

import pandas as pd

from ai_doc_classifier.common.extract import ensure_features
from ai_doc_classifier.config import Config


def run(cfg: Config) -> None:
    manifest_file = cfg.file("output", "manifest")
    out_dir = manifest_file.parent
    paths = [str(cfg.root / p) for p in pd.read_csv(manifest_file)["path"]]
    ensure_features(
        paths,
        out_dir / "tabular_features.csv",
        out_dir / "dit_embeddings.npy",
        cfg.get("workers", 6),
    )
