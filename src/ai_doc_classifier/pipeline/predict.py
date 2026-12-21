"""Step 7: score new images with the saved model."""

from __future__ import annotations

from pathlib import Path

import joblib

from ai_doc_classifier.common.embeddings import dit_embeddings


def predict_images(model_file: Path, images: list[str], threshold: str = "balanced") -> list[dict]:
    """For each image return the label, the score and the threshold used.

    The score is the model's probability that the document is invalid. A score above the
    threshold means invalid. `threshold` is a name saved by `train` or a number.
    """
    bundle = joblib.load(model_file)
    thr = bundle["thresholds"].get(threshold)
    if thr is None:
        thr = float(threshold)
    scores = bundle["model"].predict_proba(dit_embeddings(images))[:, 1]
    return [
        {
            "image": img,
            "label": "invalid" if s > thr else "valid",
            "score": float(s),
            "threshold": thr,
        }
        for img, s in zip(images, scores, strict=True)
    ]
