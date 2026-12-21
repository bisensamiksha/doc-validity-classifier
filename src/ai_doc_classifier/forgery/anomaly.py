"""Step 1c of the forgery study: autoencoder and Deep SAD on frozen embeddings.

Both learn what a real document looks like. A forged document that looks unusual gets a high score.
Deep SAD (Ruff et al., ICLR 2020) also uses the few known forged documents to push them away.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler
from torch import nn

from ai_doc_classifier.config import Config
from ai_doc_classifier.forgery.evaluate import load
from ai_doc_classifier.metrics import bootstrap_ci, summarize

log = logging.getLogger(__name__)

HIDDEN, LATENT, LR, WD = 128, 32, 1e-3, 1e-5


def _seed(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)


def _nets(d: int) -> tuple[nn.Module, nn.Module]:
    # No bias terms: Deep SAD needs this so the network cannot collapse to the centre.
    enc = nn.Sequential(
        nn.Linear(d, HIDDEN, bias=False), nn.ReLU(), nn.Linear(HIDDEN, LATENT, bias=False)
    )
    dec = nn.Sequential(
        nn.Linear(LATENT, HIDDEN, bias=False), nn.ReLU(), nn.Linear(HIDDEN, d, bias=False)
    )
    return enc, dec


def _train_autoencoder(enc, dec, X: torch.Tensor, epochs: int, batch: int = 64) -> None:
    opt = torch.optim.Adam([*enc.parameters(), *dec.parameters()], lr=LR, weight_decay=WD)
    for _ in range(epochs):
        for idx in torch.randperm(len(X)).split(batch):
            loss = ((dec(enc(X[idx])) - X[idx]) ** 2).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()


def score_autoencoder(real_train, X, seed: int, epochs: int = 40) -> np.ndarray:
    """Reconstruction error of an autoencoder trained on real documents only."""
    _seed(seed)
    scaler = StandardScaler().fit(real_train)
    train = torch.tensor(scaler.transform(real_train), dtype=torch.float32)
    enc, dec = _nets(train.shape[1])
    _train_autoencoder(enc, dec, train, epochs)
    with torch.no_grad():
        test = torch.tensor(scaler.transform(X), dtype=torch.float32)
        return ((dec(enc(test)) - test) ** 2).mean(dim=1).numpy()


def score_deep_sad(
    real_train, forged_train, X, seed: int, pretrain_epochs: int = 20, epochs: int = 40,
    eta: float = 1.0, batch: int = 64,
) -> np.ndarray:  # fmt: skip
    """Distance to a centre. Real documents are pulled in, known forged ones pushed out."""
    _seed(seed)
    scaler = StandardScaler().fit(real_train)
    real = torch.tensor(scaler.transform(real_train), dtype=torch.float32)
    forged_train = np.asarray(forged_train).reshape(-1, real.shape[1])
    forged = torch.tensor(
        scaler.transform(forged_train) if len(forged_train) else forged_train, dtype=torch.float32
    )
    enc, dec = _nets(real.shape[1])
    _train_autoencoder(enc, dec, real, pretrain_epochs)
    with torch.no_grad():
        centre = enc(real).mean(dim=0)
        centre[(centre.abs() < 0.1)] = 0.1  # keep every coordinate away from 0, as in the paper
    opt = torch.optim.Adam(enc.parameters(), lr=LR, weight_decay=WD)
    n_forged = len(forged)
    for _ in range(epochs):
        for idx in torch.randperm(len(real)).split(batch):
            d_real = ((enc(real[idx]) - centre) ** 2).sum(dim=1).mean()
            loss = d_real
            if n_forged:
                d_forged = ((enc(forged) - centre) ** 2).sum(dim=1)
                loss = loss + eta * (1.0 / (d_forged + 1e-6)).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    with torch.no_grad():
        test = torch.tensor(scaler.transform(X), dtype=torch.float32)
        return ((enc(test) - centre) ** 2).sum(dim=1).numpy()


def run(cfg: Config, epochs: int | None = None) -> pd.DataFrame:
    if epochs is None:
        epochs = cfg.get("anomaly", {}).get("epochs", 40)
    out_dir, manifest, sets = load(cfg)
    y = manifest["label"].to_numpy()
    groups = manifest["customer_id"].to_numpy()
    folds = manifest["fold"].to_numpy()
    seed = cfg["seed"]
    rows = []
    for feat in ("dit", "tiledit"):
        if feat not in sets:
            continue
        X = sets[feat]
        for method in ("autoencoder", "deep_sad", "deep_sad_no_forged"):
            score = np.zeros(len(y))
            for f in np.unique(folds):
                te = folds == f
                real = X[(~te) & (y == 0)]
                forged = X[(~te) & (y == 1)]
                if method == "autoencoder":
                    score[te] = score_autoencoder(real, X[te], seed, epochs)
                elif method == "deep_sad":
                    score[te] = score_deep_sad(real, forged, X[te], seed, epochs=epochs)
                else:  # same network, but the forged documents are not shown to it
                    score[te] = score_deep_sad(real, forged[:0], X[te], seed, epochs=epochs)
            res = summarize(y, score)
            lo, hi = bootstrap_ci(y, score, groups, "roc_auc", n_boot=500, seed=seed)
            rows.append({
                "run": f"{feat}/{method}",
                "ROC-AUC": f"{res['roc_auc']:.3f} ({lo:.2f}-{hi:.2f})",
                "PR-AUC": f"{res['pr_auc']:.3f}",
                "recall@5%FA": f"{res['found_at_5pct']}/{res['n_forged']}",
                "recall@21%FA": f"{res['found_at_21pct']}/{res['n_forged']}",
            })  # fmt: skip
            log.info("%s", rows[-1])
            pd.DataFrame({"file": manifest.file, "label": y, "score": score}).to_csv(
                out_dir / f"oof_{feat}_{method}.csv", index=False
            )
    table = pd.DataFrame(rows)
    log.info("Pooled out-of-fold results (chance: ROC-AUC 0.5):\n%s", table.to_string(index=False))
    return table
