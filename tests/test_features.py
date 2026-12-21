import math

import numpy as np
from PIL import Image

from ai_doc_classifier.features import forensic_features, metadata_features


def _save(tmp_path, name, fmt):
    rng = np.random.default_rng(0)
    arr = (rng.random((120, 90, 3)) * 255).astype("uint8")
    path = tmp_path / name
    Image.fromarray(arr).save(path, format=fmt)
    return path


def test_features_have_same_keys_for_jpeg_and_png(tmp_path):
    jpg = _save(tmp_path, "a.jpeg", "JPEG")
    png = _save(tmp_path, "b.png", "PNG")
    assert forensic_features(jpg).keys() == forensic_features(png).keys()
    assert metadata_features(jpg).keys() == metadata_features(png).keys()


def test_features_are_finite(tmp_path):
    path = _save(tmp_path, "a.jpeg", "JPEG")
    for feats in (forensic_features(path), metadata_features(path)):
        assert all(math.isfinite(v) for v in feats.values())


def test_metadata_flags_format(tmp_path):
    jpg = metadata_features(_save(tmp_path, "a.jpeg", "JPEG"))
    png = metadata_features(_save(tmp_path, "b.png", "PNG"))
    assert jpg["is_jpeg"] == 1 and png["is_jpeg"] == 0
    assert png["is_png"] == 1
