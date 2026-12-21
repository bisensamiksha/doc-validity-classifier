"""Step 2: tabular features and frozen DiT embeddings for every document in the manifest."""

from __future__ import annotations

import pandas as pd

from ai_doc_classifier.common.extract import ensure_features
from ai_doc_classifier.config import Config


def run(cfg: Config) -> None:
    out = cfg.file("output", "dir")
    m = pd.read_csv(out / "manifest.csv")
    paths = [str(cfg.root / p) for p in m["path"]]
    ensure_features(paths, out / "tabular.csv", out / "dit.npy", cfg.get("workers", 6))
