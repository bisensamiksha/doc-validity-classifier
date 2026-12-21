import numpy as np
from sklearn.metrics import roc_auc_score

from ai_doc_classifier.forgery.anomaly import score_autoencoder, score_deep_sad


def _toy(seed=0, d=20):
    rng = np.random.default_rng(seed)
    basis = rng.normal(size=(3, d))
    normal = rng.normal(size=(300, 3)) @ basis + rng.normal(0, 0.05, (300, d))
    test_normal = rng.normal(size=(60, 3)) @ basis + rng.normal(0, 0.05, (60, d))
    anomalies = rng.normal(0, 1.5, size=(20, d))  # off the 3-D subspace
    return normal, anomalies, test_normal


def test_autoencoder_scores_anomalies_higher():
    normal, anomalies, test_normal = _toy()
    X = np.vstack([test_normal, anomalies])
    y = np.r_[np.zeros(60), np.ones(20)]
    s = score_autoencoder(normal, X, seed=1, epochs=60)
    assert roc_auc_score(y, s) > 0.9


def test_deep_sad_scores_anomalies_higher():
    normal, anomalies, test_normal = _toy()
    X = np.vstack([test_normal, anomalies[10:]])
    y = np.r_[np.zeros(60), np.ones(10)]
    s = score_deep_sad(normal, anomalies[:10], X, seed=1, pretrain_epochs=30, epochs=40)
    assert roc_auc_score(y, s) > 0.9


def test_scores_are_reproducible_and_finite():
    normal, anomalies, test_normal = _toy()
    a = score_autoencoder(normal, test_normal, seed=3, epochs=5)
    b = score_autoencoder(normal, test_normal, seed=3, epochs=5)
    assert np.allclose(a, b) and np.isfinite(a).all()


def test_deep_sad_works_without_forged_examples():
    normal, anomalies, test_normal = _toy()
    s = score_deep_sad(normal, anomalies[:0], test_normal, seed=1, pretrain_epochs=2, epochs=2)
    assert s.shape == (60,) and np.isfinite(s).all()
