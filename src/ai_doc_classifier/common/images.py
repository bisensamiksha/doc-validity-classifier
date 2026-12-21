"""Image helpers used by every feature extractor."""

from __future__ import annotations

import hashlib
import io
from pathlib import Path

from PIL import Image

from ai_doc_classifier.common.constants import JPEG_QUALITY


def load_rgb(path: str | Path) -> Image.Image:
    """Open an image file and return it as a loaded RGB image."""
    with Image.open(path) as im:
        return im.convert("RGB")


def jpeg_roundtrip(rgb: Image.Image, quality: int = JPEG_QUALITY) -> Image.Image:
    """Save as JPEG in memory and read it back. Used for error level analysis."""
    buf = io.BytesIO()
    rgb.save(buf, format="JPEG", quality=quality)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def inspect_image(path: Path) -> dict:
    """File size, SHA-1 of the bytes and image facts. A decode error is reported, not raised."""
    raw = path.read_bytes()
    info = {"bytes": len(raw), "sha1": hashlib.sha1(raw).hexdigest(), "decode_ok": True}
    try:
        with Image.open(path) as im:
            info.update(fmt=im.format, width=im.width, height=im.height, mode=im.mode)
            im.load()
    except Exception as exc:  # report, do not stop
        info.update(decode_ok=False, error=repr(exc))
    return info
