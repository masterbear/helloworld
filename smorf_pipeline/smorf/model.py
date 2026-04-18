"""Classifier backbones.

- LGBMModel: tabular features only, strong baseline.
- EsmHeadModel: concatenates tabular features with ESM embedding and fits
  an MLP head; the ESM model itself stays frozen by default (fast, and
  works with the small positive set size).

Both implement fit / predict_proba for a uniform training loop.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class LGBMModel:
    params: dict[str, Any] = field(default_factory=lambda: {
        "objective": "binary",
        "metric": "average_precision",
        "learning_rate": 0.05,
        "num_leaves": 63,
        "feature_fraction": 0.8,
        "bagging_fraction": 0.8,
        "bagging_freq": 5,
        "min_data_in_leaf": 20,
        "verbose": -1,
    })
    n_estimators: int = 2000
    early_stopping_rounds: int = 100
    model_: Any = None

    def fit(self, X, y, *, sample_weight=None, eval_set=None):
        import lightgbm as lgb
        dtrain = lgb.Dataset(X, label=y, weight=sample_weight)
        valid = None
        if eval_set is not None:
            Xv, yv = eval_set
            valid = [lgb.Dataset(Xv, label=yv, reference=dtrain)]
        self.model_ = lgb.train(
            self.params,
            dtrain,
            num_boost_round=self.n_estimators,
            valid_sets=valid,
            callbacks=[lgb.early_stopping(self.early_stopping_rounds)] if valid else None,
        )
        return self

    def predict_proba(self, X) -> np.ndarray:
        p = self.model_.predict(X)
        return np.stack([1 - p, p], axis=1)


class EsmHeadModel:
    """Frozen ESM embedding + MLP head over [embed, tabular]."""

    def __init__(self, hidden: int = 256, epochs: int = 20, lr: float = 1e-3,
                 device: str | None = None):
        import torch
        self.torch = torch
        self.hidden = hidden
        self.epochs = epochs
        self.lr = lr
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.net: Any = None

    def _build(self, in_dim: int):
        nn = self.torch.nn
        return nn.Sequential(
            nn.Linear(in_dim, self.hidden), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(self.hidden, self.hidden // 2), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(self.hidden // 2, 1),
        ).to(self.device)

    def fit(self, X, y, *, sample_weight=None, eval_set=None):
        torch = self.torch
        X_t = torch.tensor(X, dtype=torch.float32, device=self.device)
        y_t = torch.tensor(y, dtype=torch.float32, device=self.device).unsqueeze(1)
        w_t = (torch.tensor(sample_weight, dtype=torch.float32, device=self.device)
               .unsqueeze(1) if sample_weight is not None else None)

        self.net = self._build(X.shape[1])
        opt = torch.optim.AdamW(self.net.parameters(), lr=self.lr, weight_decay=1e-4)
        loss_fn = torch.nn.BCEWithLogitsLoss(reduction="none")

        for _ in range(self.epochs):
            self.net.train()
            logits = self.net(X_t)
            loss = loss_fn(logits, y_t)
            if w_t is not None:
                loss = loss * w_t
            opt.zero_grad()
            loss.mean().backward()
            opt.step()
        return self

    def predict_proba(self, X) -> np.ndarray:
        torch = self.torch
        self.net.eval()
        with torch.no_grad():
            p = torch.sigmoid(self.net(
                torch.tensor(X, dtype=torch.float32, device=self.device)
            )).cpu().numpy().ravel()
        return np.stack([1 - p, p], axis=1)
