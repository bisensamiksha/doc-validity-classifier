import math

import numpy as np
from PIL import Image

from ai_doc_classifier.forgery.tiles import tile_features


def _base(rng, h=1200, w=900):
    y = np.linspace(80, 170, h)[:, None, None]
    arr = np.repeat(np.repeat(y, w, axis=1), 3, axis=2) + rng.normal(0, 1.0, (h, w, 3))
    return arr


def _save(tmp_path, arr, name, fmt="PNG"):
    path = tmp_path / name
    Image.fromarray(np.clip(arr, 0, 255).astype("uint8")).save(path, format=fmt)
    return path


def test_pasted_noisy_band_raises_seam_features(tmp_path):
    rng = np.random.default_rng(0)
    clean = _base(rng)
    pasted = clean.copy()
    pasted[700:1000] += rng.normal(0, 25.0, pasted[700:1000].shape)  # different noise level
    f_clean = tile_features(_save(tmp_path, clean, "clean.png"))
    f_pasted = tile_features(_save(tmp_path, pasted, "pasted.png"))
    assert f_pasted["noise_seam_row"] > 3 * f_clean["noise_seam_row"]


def test_same_keys_and_finite(tmp_path):
    rng = np.random.default_rng(1)
    a = tile_features(_save(tmp_path, _base(rng, 300, 200), "a.png"))
    b = tile_features(_save(tmp_path, _base(rng, 300, 200), "b.jpeg", "JPEG"))
    assert a.keys() == b.keys()
    assert len(a) == 30
    assert all(math.isfinite(v) for v in a.values())
