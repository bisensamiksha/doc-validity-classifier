"""Step 4: fine-tune DiT for valid or invalid. The last blocks and the head are trained.

Fold 0 of the training documents is the validation set (early stopping, thresholds).
The test documents are scored only with the best epoch.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

from ai_doc_classifier.common.constants import DIT_MODEL_ID
from ai_doc_classifier.common.embeddings import load_processor, pick_device
from ai_doc_classifier.common.images import load_rgb
from ai_doc_classifier.config import Config

log = logging.getLogger(__name__)

DEFAULTS = {
    "epochs": 8,
    "batch": 16,
    "unfreeze_blocks": 4,
    "patience": 3,
    "lr_head": 1e-3,
    "lr_blocks": 3e-5,
    "weight_decay": 0.01,
}


def load_tensors(paths: list[str], proc) -> torch.Tensor:
    out = []
    for i in range(0, len(paths), 64):
        imgs = [load_rgb(p) for p in paths[i : i + 64]]
        out.append(proc(images=imgs, return_tensors="pt")["pixel_values"])
    return torch.cat(out)


def predict(model, X: torch.Tensor, device: str) -> np.ndarray:
    model.eval()
    s = []
    with torch.no_grad():
        for i in range(0, len(X), 32):
            logits = model(pixel_values=X[i : i + 32].to(device)).logits
            s.append(torch.softmax(logits, dim=1)[:, 1].cpu().numpy())
    return np.concatenate(s)


def build_classifier():
    """The pretrained DiT with a new two-class head."""
    from transformers import BeitForImageClassification

    return BeitForImageClassification.from_pretrained(
        DIT_MODEL_ID, num_labels=2, ignore_mismatched_sizes=True
    )


def run(cfg: Config, epochs: int | None = None) -> dict:
    hp = {**DEFAULTS, **cfg.get("finetune", {})}
    if epochs is not None:
        hp["epochs"] = epochs
    if hp["unfreeze_blocks"] < 1:
        raise ValueError("unfreeze_blocks must be at least 1")
    out = cfg.file("output", "dir")
    m = pd.read_csv(out / "manifest.csv")
    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    device = pick_device()
    proc = load_processor()
    X = load_tensors([str(cfg.root / p) for p in m["path"]], proc)
    y = torch.tensor(m["label"].to_numpy())
    tr = np.flatnonzero((m["split"] == "train") & (m["fold"] != 0))
    va = np.flatnonzero((m["split"] == "train") & (m["fold"] == 0))
    te = np.flatnonzero(m["split"] == "test")
    log.info("train %d (invalid %d), val %d, test %d", len(tr), int(y[tr].sum()), len(va), len(te))

    model = build_classifier().to(device)
    for p in model.parameters():
        p.requires_grad = False
    layers = model.beit.layers
    last = layers[-hp["unfreeze_blocks"] :]
    train_params = list(model.classifier.parameters())
    for blk in last:
        train_params += list(blk.parameters())
    if getattr(model.beit, "pooler", None) is not None:
        train_params += list(model.beit.pooler.parameters())
    for p in train_params:
        p.requires_grad = True
    opt = torch.optim.AdamW(
        [
            {"params": model.classifier.parameters(), "lr": hp["lr_head"]},
            {"params": [p for blk in last for p in blk.parameters()], "lr": hp["lr_blocks"]},
        ],
        weight_decay=hp["weight_decay"],
    )
    n1 = int(y[tr].sum())
    w = torch.tensor([1.0, (len(tr) - n1) / n1]).float().to(device)
    loss_fn = torch.nn.CrossEntropyLoss(weight=w)

    best, best_ep, bad = -1.0, -1, 0
    history = []
    rng = np.random.default_rng(cfg["seed"])
    for ep in range(hp["epochs"]):
        model.train()
        order = rng.permutation(tr)
        tot = 0.0
        for i in range(0, len(order), hp["batch"]):
            idx = order[i : i + hp["batch"]]
            xb, yb = X[idx].to(device), y[idx].to(device)
            loss = loss_fn(model(pixel_values=xb).logits, yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(idx)
        sv = predict(model, X[va], device)
        auc = roc_auc_score(y[va].numpy(), sv)
        history.append({"epoch": ep + 1, "loss": tot / len(tr), "val_auc": auc})
        log.info("epoch %d: loss %.3f  val AUC %.3f", ep + 1, tot / len(tr), auc)
        if auc > best:
            best, best_ep, bad = auc, ep + 1, 0
            np.savez(
                out / "ft_scores.npz",
                val_idx=va,
                val=sv,
                test_idx=te,
                test=predict(model, X[te], device),
                epoch=best_ep,
                val_auc=best,
            )
        else:
            bad += 1
            if bad >= hp["patience"]:
                break
    log.info("best epoch %d, val AUC %.3f", best_ep, best)
    return {"best_epoch": best_ep, "best_val_auc": best, "history": history}
