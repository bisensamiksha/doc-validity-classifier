"""Step 1b of the forgery study: tile features that find a region unlike its neighbours."""

from __future__ import annotations

import logging
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageFilter

from ai_doc_classifier.common.embeddings import load_encoder, pooled_patch_tokens
from ai_doc_classifier.common.images import jpeg_roundtrip, load_rgb
from ai_doc_classifier.config import Config

log = logging.getLogger(__name__)

WIDTH = 900  # every image is scaled to this width, so tiles are comparable
TILE = 64
EPS = 1e-6
MAX_HEIGHT = 4000


def _load(path: Path) -> Image.Image:
    rgb = load_rgb(path)
    h = max(TILE * 2, round(rgb.height * WIDTH / rgb.width))
    return rgb.resize((WIDTH, min(h, MAX_HEIGHT)), Image.LANCZOS)


def _tiles(a: np.ndarray) -> np.ndarray:
    h, w = (a.shape[0] // TILE) * TILE, (a.shape[1] // TILE) * TILE
    return a[:h, :w].reshape(h // TILE, TILE, w // TILE, TILE).mean(axis=(1, 3))


def _maps(rgb: Image.Image) -> dict[str, np.ndarray]:
    gray_img = rgb.convert("L")
    g = np.asarray(gray_img, dtype="float32")
    lap = -4 * g
    lap[1:] += g[:-1]
    lap[:-1] += g[1:]
    lap[:, 1:] += g[:, :-1]
    lap[:, :-1] += g[:, 1:]
    resid = g - np.asarray(gray_img.filter(ImageFilter.MedianFilter(3)), dtype="float32")
    ela = np.abs(
        np.asarray(rgb, dtype="int16") - np.asarray(jpeg_roundtrip(rgb), dtype="int16")
    ).mean(axis=2)
    t_g, t_g2 = _tiles(g), _tiles(g * g)
    return {
        "sharp": np.log1p(_tiles(lap * lap)),
        "noise": np.log1p(_tiles(np.abs(resid))),
        "ela": np.log1p(_tiles(ela)),
        "bright": t_g,
        "contrast": np.sqrt(np.maximum(t_g2 - t_g * t_g, 0)),
    }


def _seam(t: np.ndarray, axis: int) -> float:
    """Largest step between two neighbouring tile bands, taken as the median over the band."""
    d = np.abs(np.diff(t, axis=axis))
    per_boundary = np.median(d, axis=1 - axis)
    return float(per_boundary.max() / (np.abs(t).mean() + EPS))


def tile_features(path: Path) -> dict:
    feats = {}
    for name, t in _maps(_load(Path(path))).items():
        mean = np.abs(t).mean() + EPS
        feats[f"{name}_seam_row"] = _seam(t, 0)
        feats[f"{name}_seam_col"] = _seam(t, 1)
        feats[f"{name}_row_cv"] = float(t.mean(axis=1).std() / mean)
        feats[f"{name}_col_cv"] = float(t.mean(axis=0).std() / mean)
        p10, p50, p90 = np.percentile(t, [10, 50, 90])
        feats[f"{name}_spread"] = float((p90 - p10) / (abs(p50) + EPS))
        adj = np.concatenate(
            [np.abs(np.diff(t, axis=0)).ravel(), np.abs(np.diff(t, axis=1)).ravel()]
        )
        feats[f"{name}_adj95"] = float(np.percentile(adj, 95) / mean)
    return feats


def _tile_crops(path: Path, size: int = 450, max_tiles: int = 12) -> list[Image.Image]:
    im = _load(path)
    boxes = [
        (x, y, x + size, y + size)
        for y in range(0, max(im.height - size, 0) + 1, size)
        for x in range(0, im.width - size + 1, size)
    ]
    if not boxes:
        return [im]
    keep = np.linspace(0, len(boxes) - 1, min(len(boxes), max_tiles)).round().astype(int)
    return [im.crop(boxes[i]) for i in keep]


def tile_dit_embeddings(paths: list[str]) -> np.ndarray:
    """Frozen DiT on 450px tiles at native scale. Per image: mean and std over its tiles."""
    proc, model, device = load_encoder()
    out = []
    for i, p in enumerate(paths):
        crops = _tile_crops(Path(p))
        batch = proc(images=crops, return_tensors="pt").to(device)
        emb = pooled_patch_tokens(model, batch)
        out.append(np.concatenate([emb.mean(axis=0), emb.std(axis=0)]))
        if i % 200 == 0:
            log.info("  tile DiT %d/%d", i, len(paths))
    return np.stack(out)


def run(cfg: Config, stage: str = "forensic") -> None:
    manifest_file = cfg.file("output", "manifest")
    out_dir = manifest_file.parent
    paths = [str(cfg.root / p) for p in pd.read_csv(manifest_file)["path"]]
    if stage == "forensic":
        workers = cfg.get("workers", 6)
        if workers <= 1:
            rows = [tile_features(p) for p in paths]
        else:
            with ProcessPoolExecutor(max_workers=workers) as pool:
                rows = list(pool.map(tile_features, paths, chunksize=16))
        pd.DataFrame(rows).to_csv(out_dir / "tile_features.csv", index=False)
    elif stage == "dit":
        np.save(out_dir / "tile_dit.npy", tile_dit_embeddings(paths))
    else:
        raise ValueError("stage must be 'forensic' or 'dit'")
    log.info("done: %s", stage)
