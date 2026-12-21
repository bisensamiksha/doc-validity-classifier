"""Compute the two feature tables for a list of documents, once, and cache them on disk."""

from __future__ import annotations

import logging
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from ai_doc_classifier.common.embeddings import dit_embeddings
from ai_doc_classifier.features import tabular_features

log = logging.getLogger(__name__)


def ensure_features(paths: list[str], tabular_file: Path, dit_file: Path, workers: int = 6) -> None:
    """Write the tabular features and the DiT embeddings unless they already exist."""
    tabular_file.parent.mkdir(parents=True, exist_ok=True)
    if not tabular_file.exists():
        log.info("tabular features (metadata + forensic)...")
        if workers <= 1:
            rows = [tabular_features(p) for p in paths]
        else:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                rows = list(pool.map(tabular_features, paths, chunksize=16))
        pd.DataFrame(rows).to_csv(tabular_file, index=False)
    if not dit_file.exists():
        log.info("DiT embeddings...")
        np.save(dit_file, dit_embeddings(paths))
    log.info("features ready: %s, %s", tabular_file.name, dit_file.name)
