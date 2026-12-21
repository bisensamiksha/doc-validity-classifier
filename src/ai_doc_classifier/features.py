"""Hand-made image features: file metadata and forensic statistics for one document."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

from ai_doc_classifier.common.images import jpeg_roundtrip, load_rgb

BLOCK = 16

# Columns of the metadata feature set. Every other tabular column is a forensic feature.
META = [
    "is_jpeg", "is_png", "is_webp", "width", "height", "aspect", "bytes", "bytes_per_pixel",
    "q0_mean", "q1_mean", "n_quant_tables", "has_exif", "n_exif_tags", "has_software_tag",
    "has_icc", "progressive", "is_rgba",
]  # fmt: skip


def _stats(a: np.ndarray, prefix: str) -> dict:
    a = a.astype("float64").ravel()
    mean, std = a.mean(), a.std()
    kurt = float(((a - mean) ** 4).mean() / (std**4 + 1e-9))
    return {
        f"{prefix}_mean": mean,
        f"{prefix}_std": std,
        f"{prefix}_p99": np.percentile(a, 99),
        f"{prefix}_max": a.max(),
        f"{prefix}_kurt": kurt,
    }


def _block_means(a: np.ndarray) -> np.ndarray:
    h, w = (a.shape[0] // BLOCK) * BLOCK, (a.shape[1] // BLOCK) * BLOCK
    return a[:h, :w].reshape(h // BLOCK, BLOCK, w // BLOCK, BLOCK).mean(axis=(1, 3))


def forensic_features(path: Path) -> dict:
    """Error level analysis (ELA) and noise-residual statistics, whole image and per block."""
    rgb = load_rgb(path)
    again = jpeg_roundtrip(rgb)
    ela = np.abs(np.asarray(rgb, dtype="int16") - np.asarray(again, dtype="int16")).mean(axis=2)

    gray = rgb.convert("L")
    smooth = gray.filter(ImageFilter.MedianFilter(3))
    resid = np.asarray(gray, dtype="float32") - np.asarray(smooth, dtype="float32")

    feats = {}
    feats.update(_stats(ela, "ela"))
    feats.update(_stats(np.abs(resid), "noise"))
    for name, a in (("ela", ela), ("noise", np.abs(resid))):
        blocks = _block_means(a)
        med = np.median(blocks)
        feats[f"{name}_block_cv"] = blocks.std() / (blocks.mean() + 1e-9)
        feats[f"{name}_block_maxratio"] = blocks.max() / (med + 1e-9)
        feats[f"{name}_block_hot"] = float((blocks > 2 * (blocks.mean() + 1e-9)).mean())
    return {k: float(v) for k, v in feats.items()}


def metadata_features(path: Path) -> dict:
    """File-level traces: format, size, JPEG tables, EXIF, colour profile."""
    path = Path(path)
    with Image.open(path) as im:
        fmt = im.format
        w, h = im.size
        quant = getattr(im, "quantization", None) or {}
        exif = im.getexif()
        is_jpeg = fmt == "JPEG"
        feats = {
            "is_jpeg": int(is_jpeg),
            "is_png": int(fmt == "PNG"),
            "is_webp": int(fmt == "WEBP"),
            "width": w,
            "height": h,
            "aspect": w / h,
            "bytes": path.stat().st_size,
            "bytes_per_pixel": path.stat().st_size / (w * h),
            "q0_mean": float(np.mean(quant[0])) if 0 in quant else 0.0,
            "q1_mean": float(np.mean(quant[1])) if 1 in quant else 0.0,
            "n_quant_tables": len(quant),
            "has_exif": int(len(exif) > 0),
            "n_exif_tags": len(exif),
            "has_software_tag": int(305 in exif),
            "has_icc": int("icc_profile" in im.info),
            "progressive": int(bool(im.info.get("progressive") or im.info.get("progression"))),
            "is_rgba": int(im.mode in ("RGBA", "LA")),
        }
    return {k: float(v) for k, v in feats.items()}


def tabular_features(path: str) -> dict:
    """Metadata plus forensic features for one file. Top-level so worker processes can pickle it."""
    return {**metadata_features(Path(path)), **forensic_features(Path(path))}
