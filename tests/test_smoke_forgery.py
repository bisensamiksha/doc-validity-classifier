"""Smoke tests for the forgery study on tiny fake documents.

One module-scoped fixture runs every step once, so each test can run alone.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from conftest import fake_embeddings

from ai_doc_classifier.common import extract
from ai_doc_classifier.forgery import anomaly, evaluate, features, manifest, tiles


@pytest.fixture(scope="module")
def run(forgery_project):
    mp = pytest.MonkeyPatch()
    mp.setattr(extract, "dit_embeddings", fake_embeddings)
    mp.setattr(tiles, "tile_dit_embeddings", lambda paths: fake_embeddings(paths)[:, :12])
    out = {"cfg": forgery_project}
    out["manifest"] = manifest.run(forgery_project)
    features.run(forgery_project)
    tiles.run(forgery_project, "forensic")
    tiles.run(forgery_project, "dit")
    out["table"] = evaluate.run(forgery_project)
    out["anomaly"] = anomaly.run(forgery_project, epochs=2)
    yield out
    mp.undo()


def test_manifest(run):
    df = run["manifest"]
    assert set(df.label) == {0, 1}
    assert df.groupby("customer_id").fold.nunique().max() == 1
    assert "informal" not in set(df.reason)  # informal documents are not used


def test_features_and_tiles(run):
    out = run["cfg"].file("output", "manifest").parent
    n = len(pd.read_csv(out / "manifest.csv"))
    assert np.load(out / "dit_embeddings.npy").shape[0] == n
    assert len(pd.read_csv(out / "tile_features.csv")) == n
    assert np.load(out / "tile_dit.npy").shape == (n, 12)


def test_tiles_reject_an_unknown_stage(forgery_project):
    with pytest.raises(ValueError):
        tiles.run(forgery_project, "nope")


def test_evaluate(run):
    table = run["table"]
    assert len(table) == 12  # every run, because the tile features exist
    assert table["ROC-AUC"].str.contains(r"\(").all()


def test_anomaly(run):
    assert len(run["anomaly"]) == 6  # 2 feature sets x 3 methods
