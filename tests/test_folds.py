import pandas as pd
import pytest

from ai_doc_classifier.common.folds import (
    assign_folds,
    check_no_group_overlap,
    drop_conflicting_duplicates,
)
from ai_doc_classifier.forgery.manifest import label_from_reason

FORGED = ["manipulated", "ai_generated"]


def test_label_from_reason():
    assert label_from_reason("real", "real", FORGED) == 0
    for reason in FORGED:
        assert label_from_reason(reason, "real", FORGED) == 1
    assert label_from_reason("informal", "real", FORGED) is None
    assert label_from_reason("handwritten", "real", FORGED) is None
    assert label_from_reason(float("nan"), "real", FORGED) is None
    assert label_from_reason(None, "real", FORGED) is None


def _toy_frame():
    rows = []
    # 40 customers, each with 2 real docs. 10 of them also have 1 forged doc.
    for c in range(40):
        rows += [{"customer_id": c, "label": 0}, {"customer_id": c, "label": 0}]
        if c < 10:
            rows.append({"customer_id": c, "label": 1})
    return pd.DataFrame(rows)


def test_assign_folds_groups_customers():
    df = assign_folds(_toy_frame(), n_splits=5, seed=42)
    assert set(df.fold) == {0, 1, 2, 3, 4}
    check_no_group_overlap(df)  # must not raise
    # every fold holds some forged documents
    assert (df[df.label == 1].groupby("fold").size() > 0).all()


def test_assign_folds_is_reproducible():
    a = assign_folds(_toy_frame(), n_splits=5, seed=42)
    b = assign_folds(_toy_frame(), n_splits=5, seed=42)
    assert a.fold.tolist() == b.fold.tolist()


def test_check_no_group_overlap_detects_leak():
    df = pd.DataFrame({"customer_id": [1, 1, 2], "fold": [0, 1, 1]})
    with pytest.raises(ValueError, match="customer_id"):
        check_no_group_overlap(df)


def test_drop_conflicting_duplicates():
    df = pd.DataFrame(
        {
            "file": ["a", "b", "c", "d"],
            "sha1": ["x", "x", "y", "y"],
            "label": [0, 1, 0, 0],  # x has two labels, y has one
        }
    )
    kept, dropped = drop_conflicting_duplicates(df)
    assert kept.file.tolist() == ["c", "d"]
    assert dropped.file.tolist() == ["a", "b"]
