"""PyTorch Tabular MLP wrappers compatible with scikit-learn estimators."""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, TensorDataset


class _MLPNet(nn.Module):
    def __init__(self, in_dim: int, out_dim: int, hidden_dims: Sequence[int], dropout: float):
        super().__init__()
        layers: list[nn.Module] = []
        prev = in_dim
        for h in hidden_dims:
            layers.append(nn.Linear(prev, int(h)))
            layers.append(nn.LayerNorm(int(h)))
            layers.append(nn.ReLU())
            if dropout > 0:
                layers.append(nn.Dropout(float(dropout)))
            prev = int(h)
        layers.append(nn.Linear(prev, out_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class _BaseTabularMLP(BaseEstimator):
    def __init__(
        self,
        hidden_dims: Sequence[int] = (128, 64),
        dropout: float = 0.2,
        lr: float = 2e-3,
        weight_decay: float = 1e-4,
        epochs: int = 50,
        batch_size: int = 32,
        val_fraction: float = 0.15,
        patience: int = 10,
        random_state: int = 42,
    ):
        self.hidden_dims = hidden_dims
        self.dropout = dropout
        self.lr = lr
        self.weight_decay = weight_decay
        self.epochs = epochs
        self.batch_size = batch_size
        self.val_fraction = val_fraction
        self.patience = patience
        self.random_state = random_state

    def _set_seed(self) -> None:
        torch.manual_seed(int(self.random_state))
        np.random.seed(int(self.random_state))


class TabularMLPClassifier(_BaseTabularMLP, ClassifierMixin):
    """PyTorch Multi-Layer Perceptron for tabular binary/multiclass classification."""

    def fit(self, X: np.ndarray, y: np.ndarray) -> "TabularMLPClassifier":
        self._set_seed()
        X_arr = np.asarray(X, dtype=np.float32)
        y_arr = np.asarray(y, dtype=np.int64)
        self.classes_ = np.unique(y_arr)
        n_classes = len(self.classes_)
        class_to_idx = {c: i for i, c in enumerate(self.classes_)}
        y_idx = np.array([class_to_idx[val] for val in y_arr], dtype=np.int64)

        self.in_features_ = X_arr.shape[1]
        out_dim = 1 if n_classes == 2 else n_classes

        use_val = len(X_arr) >= 40 and self.val_fraction > 0
        if use_val:
            counts = np.bincount(y_idx)
            strat = y_idx if counts.min() >= 2 and int(len(y_idx) * self.val_fraction) >= n_classes else None
            X_tr, X_val, y_tr, y_val = train_test_split(
                X_arr, y_idx, test_size=self.val_fraction, random_state=self.random_state, stratify=strat
            )
        else:
            X_tr, y_tr = X_arr, y_idx
            X_val, y_val = None, None

        self.model_ = _MLPNet(self.in_features_, out_dim, self.hidden_dims, self.dropout)
        optimizer = torch.optim.AdamW(
            self.model_.parameters(), lr=float(self.lr), weight_decay=float(self.weight_decay)
        )
        criterion = nn.BCEWithLogitsLoss() if n_classes == 2 else nn.CrossEntropyLoss()

        ds = TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr))
        loader = DataLoader(ds, batch_size=max(8, min(int(self.batch_size), len(ds))), shuffle=True)

        self.history_: list[dict[str, float]] = []
        best_val_loss = float("inf")
        best_state: dict[str, Any] | None = None
        no_improve = 0

        for epoch in range(1, int(self.epochs) + 1):
            self.model_.train()
            total_loss = 0.0
            total_n = 0
            for xb, yb in loader:
                optimizer.zero_grad()
                logits = self.model_(xb)
                if n_classes == 2:
                    loss = criterion(logits.squeeze(-1), yb.float())
                else:
                    loss = criterion(logits, yb)
                loss.backward()
                optimizer.step()
                total_loss += float(loss.item()) * len(xb)
                total_n += len(xb)

            train_loss = total_loss / max(total_n, 1)
            entry: dict[str, float] = {"epoch": float(epoch), "train_loss": round(train_loss, 5)}

            if X_val is not None and y_val is not None:
                self.model_.eval()
                with torch.no_grad():
                    v_logits = self.model_(torch.from_numpy(X_val))
                    yv_t = torch.from_numpy(y_val)
                    if n_classes == 2:
                        v_loss = float(criterion(v_logits.squeeze(-1), yv_t.float()).item())
                        v_pred = (torch.sigmoid(v_logits.squeeze(-1)) >= 0.5).long().numpy()
                    else:
                        v_loss = float(criterion(v_logits, yv_t).item())
                        v_pred = v_logits.argmax(dim=-1).numpy()
                    v_acc = float((v_pred == y_val).mean())
                entry["val_loss"] = round(v_loss, 5)
                entry["val_score"] = round(v_acc, 4)

                if v_loss < best_val_loss - 1e-4:
                    best_val_loss = v_loss
                    best_state = {k: v.detach().clone() for k, v in self.model_.state_dict().items()}
                    no_improve = 0
                else:
                    no_improve += 1
                    if no_improve >= int(self.patience):
                        self.history_.append(entry)
                        break

            self.history_.append(entry)

        if best_state is not None:
            self.model_.load_state_dict(best_state)
        self.model_.eval()
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        self.model_.eval()
        X_t = torch.from_numpy(np.asarray(X, dtype=np.float32))
        with torch.no_grad():
            logits = self.model_(X_t)
            if len(self.classes_) == 2:
                p1 = torch.sigmoid(logits.squeeze(-1)).numpy()
                return np.vstack([1.0 - p1, p1]).T
            return torch.softmax(logits, dim=-1).numpy()

    def predict(self, X: np.ndarray) -> np.ndarray:
        proba = self.predict_proba(X)
        idx = np.argmax(proba, axis=1)
        return self.classes_[idx]


class TabularMLPRegressor(_BaseTabularMLP, RegressorMixin):
    """PyTorch Multi-Layer Perceptron for tabular regression with target normalization."""

    def fit(self, X: np.ndarray, y: np.ndarray) -> "TabularMLPRegressor":
        self._set_seed()
        X_arr = np.asarray(X, dtype=np.float32)
        y_arr = np.asarray(y, dtype=np.float32)
        self.in_features_ = X_arr.shape[1]

        self.y_mean_ = float(np.mean(y_arr))
        y_std = float(np.std(y_arr))
        self.y_std_ = y_std if y_std > 1e-8 else 1.0
        y_norm = (y_arr - self.y_mean_) / self.y_std_

        use_val = len(X_arr) >= 40 and self.val_fraction > 0
        if use_val:
            X_tr, X_val, y_tr, y_val = train_test_split(
                X_arr, y_norm, test_size=self.val_fraction, random_state=self.random_state
            )
        else:
            X_tr, y_tr = X_arr, y_norm
            X_val, y_val = None, None

        self.model_ = _MLPNet(self.in_features_, 1, self.hidden_dims, self.dropout)
        optimizer = torch.optim.AdamW(
            self.model_.parameters(), lr=float(self.lr), weight_decay=float(self.weight_decay)
        )
        criterion = nn.MSELoss()

        ds = TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr))
        loader = DataLoader(ds, batch_size=max(8, min(int(self.batch_size), len(ds))), shuffle=True)

        self.history_: list[dict[str, float]] = []
        best_val_loss = float("inf")
        best_state: dict[str, Any] | None = None
        no_improve = 0

        for epoch in range(1, int(self.epochs) + 1):
            self.model_.train()
            total_loss = 0.0
            total_n = 0
            for xb, yb in loader:
                optimizer.zero_grad()
                preds = self.model_(xb).squeeze(-1)
                loss = criterion(preds, yb)
                loss.backward()
                optimizer.step()
                total_loss += float(loss.item()) * len(xb)
                total_n += len(xb)

            train_loss = total_loss / max(total_n, 1)
            entry: dict[str, float] = {"epoch": float(epoch), "train_loss": round(train_loss, 5)}

            if X_val is not None and y_val is not None:
                self.model_.eval()
                with torch.no_grad():
                    v_preds = self.model_(torch.from_numpy(X_val)).squeeze(-1)
                    yv_t = torch.from_numpy(y_val)
                    v_loss = float(criterion(v_preds, yv_t).item())
                    # Compute R^2 on validation split
                    ss_res = float(torch.sum((yv_t - v_preds) ** 2).item())
                    ss_tot = float(torch.sum((yv_t - torch.mean(yv_t)) ** 2).item())
                    v_r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-8 else 0.0
                entry["val_loss"] = round(v_loss, 5)
                entry["val_score"] = round(v_r2, 4)

                if v_loss < best_val_loss - 1e-4:
                    best_val_loss = v_loss
                    best_state = {k: v.detach().clone() for k, v in self.model_.state_dict().items()}
                    no_improve = 0
                else:
                    no_improve += 1
                    if no_improve >= int(self.patience):
                        self.history_.append(entry)
                        break

            self.history_.append(entry)

        if best_state is not None:
            self.model_.load_state_dict(best_state)
        self.model_.eval()
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        self.model_.eval()
        X_t = torch.from_numpy(np.asarray(X, dtype=np.float32))
        with torch.no_grad():
            preds_norm = self.model_(X_t).squeeze(-1).numpy()
        return preds_norm * self.y_std_ + self.y_mean_
