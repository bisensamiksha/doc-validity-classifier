"""End-to-end smoke tests on tiny fake documents. The DiT is replaced by simple statistics.

One module-scoped fixture runs every step once. Each test then checks one step, so the tests
do not depend on their order and can run alone.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch
from conftest import fake_embeddings

from ai_doc_classifier.common import extract
from ai_doc_classifier.pipeline import (
    compare,
    evaluate,
    features,
    finetune,
    manifest,
    predict,
    train,
)


def _tiny_beit():
    from transformers import BeitConfig, BeitForImageClassification

    cfg = BeitConfig(image_size=32, patch_size=8, hidden_size=16, num_hidden_layers=3,
                     num_attention_heads=2, intermediate_size=32, num_labels=2)  # fmt: skip
    return BeitForImageClassification(cfg)


def _fake_processor(images, return_tensors):
    arr = [np.asarray(im.resize((32, 32)), dtype="float32") / 255 for im in images]
    return {"pixel_values": torch.tensor(np.stack(arr)).permute(0, 3, 1, 2)}


@pytest.fixture(scope="module")
def run(valid_project):
    mp = pytest.MonkeyPatch()
    mp.setattr(extract, "dit_embeddings", fake_embeddings)
    mp.setattr(predict, "dit_embeddings", fake_embeddings)
    mp.setattr(finetune, "build_classifier", _tiny_beit)
    mp.setattr(finetune, "load_processor", lambda: _fake_processor)
    mp.setattr(finetune, "pick_device", lambda: "cpu")
    out = {"cfg": valid_project}
    out["manifest"] = manifest.run(valid_project)
    features.run(valid_project)
    out["results"] = evaluate.run(valid_project)
    out["finetune"] = finetune.run(valid_project)
    out["compare"] = compare.run(valid_project)
    out["model"] = train.run(valid_project)
    yield out
    mp.undo()


def test_manifest(run):
    m = run["manifest"]
    assert len(m) == 52
    assert set(m.split) == {"train", "test"}
    assert (m[m.split == "test"].fold == -1).all()
    train_rows = m[m.split == "train"]
    assert train_rows.groupby("customer_id").fold.nunique().max() == 1  # no customer in two folds
    assert set(m.label) == {0, 1}


def test_features(run):
    out = run["cfg"].file("output", "dir")
    assert len(pd.read_csv(out / "tabular.csv")) == 52
    assert np.load(out / "dit.npy").shape == (52, 24)


def test_evaluate(run):
    res = run["results"]
    assert {"meta/hgb", "dit/logreg C=0.1"} <= set(res.model)
    assert res.test_auc.between(0, 1).all()
    mt, _, _ = pd.read_pickle(run["cfg"].file("output", "dir") / "test_bundle.pkl")
    assert mt.incumbent_flag.isna().sum() == 1  # the incumbent skipped one document
    assert "typeclf_flag" in mt


def test_finetune_with_a_tiny_random_model(run):
    info = run["finetune"]
    assert 1 <= info["best_epoch"] <= 2 and len(info["history"]) <= 2
    ft = np.load(run["cfg"].file("output", "dir") / "ft_scores.npz")
    assert len(ft["test"]) == 12 and ((0 <= ft["test"]) & (ft["test"] <= 1)).all()


def test_finetune_rejects_zero_unfrozen_blocks(valid_project, monkeypatch):
    monkeypatch.setitem(valid_project.values, "finetune", {"unfreeze_blocks": 0})
    with pytest.raises(ValueError, match="unfreeze_blocks"):
        finetune.run(valid_project)


def test_compare(run):
    tables = run["compare"]
    assert {"incumbent", "typeclf"} <= set(tables)
    t = tables["incumbent"]
    assert "Always valid" in set(t.system) and (t.recall_inv.dropna().between(0, 1)).all()
    assert (run["cfg"].file("output", "dir") / "compare_incumbent.csv").exists()


def test_train_and_predict_match_evaluate(run, monkeypatch):
    monkeypatch.setattr(predict, "dit_embeddings", fake_embeddings)
    cfg, path = run["cfg"], run["model"]
    assert path.exists()
    out = cfg.file("output", "dir")
    m = pd.read_csv(out / "manifest.csv")
    _, scores, _ = pd.read_pickle(out / "test_bundle.pkl")
    te = m[m.split == "test"].reset_index(drop=True)
    images = [str(cfg.root / p) for p in te.path[:3]]
    got = predict.predict_images(path, images)
    expected = scores[("dit/logreg C=0.1", "all")][:3]
    assert np.allclose([r["score"] for r in got], expected, atol=1e-9)
    assert {r["label"] for r in got} <= {"valid", "invalid"}
    assert predict.predict_images(path, images[:1], threshold="0.5")[0]["threshold"] == 0.5


def test_train_c_from_config_reaches_the_saved_model(run, monkeypatch):
    import joblib

    cfg = run["cfg"]
    monkeypatch.setitem(cfg.values, "train", {"c": 1.0})
    monkeypatch.setitem(cfg.values, "model", {"file": "models/other.joblib"})
    path = train.run(cfg)
    assert joblib.load(path)["c"] == 1.0
    assert train.saved_model_name(cfg) == "dit/logreg C=1.0"


def test_train_c_outside_the_grid_is_rejected(run, monkeypatch):
    monkeypatch.setitem(run["cfg"].values, "train", {"c": 5})
    with pytest.raises(ValueError, match="c_grid"):
        train.run(run["cfg"])
