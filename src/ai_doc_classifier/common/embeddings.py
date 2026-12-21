"""Frozen DiT embeddings. One loader serves the whole-page and the tile features."""

from __future__ import annotations

import logging

import numpy as np

from ai_doc_classifier.common.constants import DIT_MODEL_ID
from ai_doc_classifier.common.images import load_rgb

log = logging.getLogger(__name__)


def pick_device() -> str:
    import torch

    return "mps" if torch.backends.mps.is_available() else "cpu"


def load_processor():
    from transformers import AutoImageProcessor

    return AutoImageProcessor.from_pretrained(DIT_MODEL_ID)


def load_encoder():
    """Return (processor, frozen DiT encoder in eval mode, device)."""
    from transformers import AutoModel

    device = pick_device()
    model = AutoModel.from_pretrained(DIT_MODEL_ID).to(device).eval()
    return load_processor(), model, device


def pooled_patch_tokens(model, batch) -> np.ndarray:
    """Average the patch vectors of each image. Skip the class token."""
    import torch

    with torch.no_grad():
        hidden = model(**batch).last_hidden_state
    return hidden[:, 1:].mean(dim=1).cpu().numpy()


def dit_embeddings(paths: list[str], batch_size: int = 16) -> np.ndarray:
    """One 768-number vector per image from the frozen DiT. No training."""
    proc, model, device = load_encoder()
    out = []
    for i in range(0, len(paths), batch_size):
        imgs = [load_rgb(p) for p in paths[i : i + batch_size]]
        batch = proc(images=imgs, return_tensors="pt").to(device)
        out.append(pooled_patch_tokens(model, batch))
        if (i // batch_size) % 20 == 0:
            log.info("  DiT %d/%d", i, len(paths))
    return np.concatenate(out)
