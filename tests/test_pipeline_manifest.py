from pathlib import Path

import pandas as pd

from ai_doc_classifier.config import Config
from ai_doc_classifier.pipeline.manifest import finalize

CFG = Config({"n_splits": 3, "seed": 42}, Path("."), Path("x.toml"))


def _docs():
    rows = []
    for i in range(60):
        rows.append({"file": f"a{i}", "customer_id": i // 2, "label": int(i % 4 == 0),
                     "sha1": f"h{i}", "split": "train"})  # fmt: skip
    for i in range(10):
        rows.append({"file": f"t{i}", "customer_id": 1000 + i, "label": int(i % 3 == 0),
                     "sha1": f"t{i}", "split": "test"})  # fmt: skip
    return pd.DataFrame(rows)


def test_no_customer_in_two_folds_and_test_has_no_fold():
    out = finalize(_docs(), CFG)
    train = out[out.split == "train"]
    assert train.groupby("customer_id").fold.nunique().max() == 1
    assert (out[out.split == "test"].fold == -1).all()


def test_train_copy_of_a_test_file_is_removed():
    df = _docs()
    df.loc[0, "sha1"] = "t0"  # same bytes as a test file
    out = finalize(df, CFG)
    assert "a0" not in set(out.file)


def test_same_bytes_with_two_labels_are_both_removed():
    df = _docs()
    df.loc[1, "sha1"] = df.loc[0, "sha1"]
    df.loc[0, "label"], df.loc[1, "label"] = 0, 1
    out = finalize(df, CFG)
    assert not {"a0", "a1"} & set(out.file)


def test_customer_in_both_splits_is_flagged():
    df = _docs()
    df.loc[df.file == "t0", "customer_id"] = 3
    out = finalize(df, CFG)
    assert out[out.customer_id == 3].customer_in_both.all()
