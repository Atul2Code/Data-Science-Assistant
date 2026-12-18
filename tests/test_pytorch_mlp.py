"""Tests for PyTorch Tabular MLP classifier and regressor."""

from __future__ import annotations

import numpy as np
from sklearn.datasets import make_classification, make_regression

from adsa.models import TabularMLPClassifier, TabularMLPRegressor


def test_pytorch_mlp_binary_classification():
    X, y = make_classification(
        n_samples=160, n_features=10, n_informative=6, random_state=42
    )
    clf = TabularMLPClassifier(
        hidden_dims=(32, 16), epochs=15, batch_size=32, random_state=42
    )
    clf.fit(X, y)

    proba = clf.predict_proba(X[:10])
    preds = clf.predict(X[:10])
    assert proba.shape == (10, 2)
    assert np.allclose(proba.sum(axis=1), 1.0, atol=1e-4)
    assert preds.shape == (10,)
    assert len(clf.history_) >= 1
    assert "train_loss" in clf.history_[0]


def test_pytorch_mlp_multiclass_classification():
    X, y = make_classification(
        n_samples=180, n_features=10, n_informative=6, n_classes=3, random_state=9
    )
    clf = TabularMLPClassifier(hidden_dims=(32, 16), epochs=12, random_state=9)
    clf.fit(X, y)

    proba = clf.predict_proba(X[:8])
    assert proba.shape == (8, 3)
    assert np.allclose(proba.sum(axis=1), 1.0, atol=1e-4)


def test_pytorch_mlp_regression():
    X, y = make_regression(n_samples=160, n_features=8, noise=5.0, random_state=42)
    y = y * 10.0 + 500.0  # Verify target scaling works cleanly
    reg = TabularMLPRegressor(hidden_dims=(32, 16), epochs=20, random_state=42)
    reg.fit(X, y)

    preds = reg.predict(X[:12])
    assert preds.shape == (12,)
    assert np.isfinite(preds).all()
    assert len(reg.history_) >= 1
