"""Fake projects for the smoke tests. They draw tiny images in a temp folder. No real data."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from ai_doc_classifier.config import load_config


def fake_embeddings(paths) -> np.ndarray:
    """Stand-in for the DiT: 24 numbers per image, made from simple pixel statistics."""
    rows = []
    for p in paths:
        a = np.asarray(Image.open(p).convert("L"), dtype="float64")
        rng = np.random.default_rng(int(a.sum()) % 2**32)
        rows.append(np.r_[a.mean(), a.std(), a.max(), rng.normal(size=21)])
    return np.array(rows)


def _draw(path, invalid: bool, rng, size=(120, 160)) -> None:
    base = 150 if invalid else 90  # invalid documents are brighter, so a model can learn it
    arr = np.clip(rng.normal(base, 30, (*size, 3)), 0, 255).astype("uint8")
    Image.fromarray(arr).save(path, format="JPEG")


def _make_images(root, names_labels, folder, rng):
    d = root / "data" / "images" / folder
    d.mkdir(parents=True, exist_ok=True)
    for name, invalid in names_labels:
        _draw(d / f"{name}.jpeg", invalid, rng)


def _toml(root, name, text):
    (root / "configs").mkdir(exist_ok=True)
    path = root / "configs" / name
    path.write_text(text)
    return path


@pytest.fixture(scope="module")
def valid_project(tmp_path_factory):
    """40 training and 12 test documents, a label sheet, and a type-classifier CSV."""
    root = tmp_path_factory.mktemp("valid")
    rng = np.random.default_rng(0)
    rows = []
    for i in range(40):  # 20 customers with 2 documents each. Every third is invalid.
        rows.append(("train", f"tr{i}", i // 2, i % 3 == 0))
    for i in range(12):  # 12 more customers in the test folder
        rows.append(("test", f"te{i}", 100 + i, i % 3 == 0))
    for folder in ("train", "test"):
        _make_images(root, [(n, inv) for f, n, _, inv in rows if f == folder], folder, rng)
    sheet = pd.DataFrame(
        {
            "file": [f"{n}.jpeg" for _, n, _, _ in rows],
            "folder": [f for f, *_ in rows],
            "customer_id": [c for _, _, c, _ in rows],
            "document_id": range(len(rows)),
            "is_valid": [not inv for *_, inv in rows],
            "reason": "x",
        }
    )
    te = [r for r in rows if r[0] == "test"]
    test_sheet = pd.DataFrame(
        {
            "file": [f"{n}.jpeg" for _, n, _, _ in te],
            "customer_id": [c for _, _, c, _ in te],
            "incumbent_is_valid": [np.nan if i == 0 else float(not (i % 3 == 0 or i == 4))
                                   for i in range(len(te))],
        }
    )  # fmt: skip
    with pd.ExcelWriter(root / "labels.xlsx") as xl:
        sheet.to_excel(xl, sheet_name="train", index=False)
        test_sheet.to_excel(xl, sheet_name="test", index=False)
    pd.DataFrame(
        {
            "file": [f"{n}.jpeg" for _, n, _, _ in te],
            "predicted_class": ["unknown" if i % 2 == 0 else "ticket" for i in range(len(te))],
            "prob_unknown": np.linspace(0.1, 0.9, len(te)),
        }
    ).to_csv(root / "type_clf.csv", index=False)
    path = _toml(
        root,
        "valid.toml",
        """
seed = 42
n_splits = 3
workers = 1
[data]
labels_xlsx = "labels.xlsx"
train_sheet = "train"
test_sheet = "test"
[data.columns]
file = "file"
folder = "folder"
customer_id = "customer_id"
document_id = "document_id"
is_valid = "is_valid"
reason = "reason"
incumbent_is_valid = "incumbent_is_valid"
[data.folders]
train = "train"
test = "test"
[images]
train_dir = "data/images/train"
test_dir = "data/images/test"
[type_classifier]
csv = "type_clf.csv"
file_column = "file"
class_column = "predicted_class"
unknown_class = "unknown"
unknown_prob_column = "prob_unknown"
[finetune]
epochs = 2
batch = 8
unfreeze_blocks = 2
[output]
dir = "out"
[model]
file = "models/m.joblib"
""",
    )
    return load_config(path)


@pytest.fixture(scope="module")
def forgery_project(tmp_path_factory):
    """36 training and 6 test documents. A quarter of the training documents are forged."""
    root = tmp_path_factory.mktemp("forgery")
    rng = np.random.default_rng(1)
    rows = []
    for i in range(36):  # 12 customers with 3 documents each
        reason = "manipulated" if i % 4 == 0 else ("informal" if i % 9 == 1 else "real")
        rows.append(("train", f"tr{i}", i // 3, reason))
    for i in range(6):
        rows.append(("test", f"te{i}", 100 + i, "manipulated" if i < 2 else "real"))
    for folder in ("train", "test"):
        _make_images(
            root, [(n, r == "manipulated") for f, n, _, r in rows if f == folder], folder, rng
        )
    sheet = pd.DataFrame(
        {
            "file": [f"{n}.jpeg" for _, n, _, _ in rows],
            "folder": [f for f, *_ in rows],
            "customer_id": [c for _, _, c, _ in rows],
            "document_id": range(len(rows)),
            "reason": [r for *_, r in rows],
        }
    )
    comp = pd.DataFrame(
        {
            "file": [f"te{i}.jpeg" for i in range(6)],
            "incumbent_is_valid": [0.0, 1.0, 1.0, 0.0, 1.0, 1.0],
        }
    )
    with pd.ExcelWriter(root / "labels.xlsx") as xl:
        sheet.to_excel(xl, sheet_name="labels", index=False)
        comp.to_excel(xl, sheet_name="comparison", index=False)
    path = _toml(
        root,
        "forgery.toml",
        """
seed = 42
n_splits = 3
workers = 1
[data]
labels_xlsx = "labels.xlsx"
labels_sheet = "labels"
comparison_sheet = "comparison"
[data.columns]
file = "file"
folder = "folder"
customer_id = "customer_id"
document_id = "document_id"
reason = "reason"
incumbent_is_valid = "incumbent_is_valid"
[data.reasons]
real = "real"
forged = ["manipulated", "ai_generated"]
[data.folders]
train = "train"
test = "test"
[images]
train_dir = "data/images/train"
test_dir = "data/images/test"
[output]
manifest = "out/manifest.csv"
""",
    )
    return load_config(path)
