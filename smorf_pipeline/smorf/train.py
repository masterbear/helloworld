"""Leave-one-species-out training + evaluation.

Input: a labeled pandas DataFrame (per species) from `integrate.py` plus a
feature matrix (tabular + optional embeddings). Output: trained model + a
report with per-fold metrics.

Why LOSO: random k-fold overestimates performance when homologous smORFs
across species end up split between train and test. LOSO tells you whether
the model generalizes to an unseen species, which is the actual use case.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score


@dataclass
class FoldReport:
    held_out_species: str
    pr_auc: float
    roc_auc: float
    n_train: int
    n_test: int
    n_test_pos: int


def loso_cv(
    df: pd.DataFrame,
    feature_cols: list[str],
    model_factory: Callable[[], Any],
    label_col: str = "label",
    weight_col: str = "weight",
    species_col: str = "species",
) -> tuple[list[FoldReport], Any]:
    """Run LOSO CV; return per-fold reports and a final model trained on all data."""
    species = sorted(df[species_col].unique())
    reports: list[FoldReport] = []
    for sp in species:
        train = df[df[species_col] != sp]
        test = df[df[species_col] == sp]
        if test.empty or train.empty:
            continue

        Xtr = train[feature_cols].to_numpy(dtype=np.float32)
        ytr = train[label_col].to_numpy(dtype=np.int32)
        wtr = train[weight_col].to_numpy(dtype=np.float32)
        Xte = test[feature_cols].to_numpy(dtype=np.float32)
        yte = test[label_col].to_numpy(dtype=np.int32)

        model = model_factory()
        model.fit(Xtr, ytr, sample_weight=wtr, eval_set=(Xte, yte))
        proba = model.predict_proba(Xte)[:, 1]

        reports.append(FoldReport(
            held_out_species=sp,
            pr_auc=float(average_precision_score(yte, proba)),
            roc_auc=float(roc_auc_score(yte, proba)) if len(set(yte)) > 1 else float("nan"),
            n_train=len(train), n_test=len(test), n_test_pos=int(yte.sum()),
        ))

    # final model on all data
    X = df[feature_cols].to_numpy(dtype=np.float32)
    y = df[label_col].to_numpy(dtype=np.int32)
    w = df[weight_col].to_numpy(dtype=np.float32)
    final = model_factory()
    final.fit(X, y, sample_weight=w)
    return reports, final


def save_reports(reports: list[FoldReport], path: str | Path) -> None:
    pd.DataFrame([r.__dict__ for r in reports]).to_csv(path, sep="\t", index=False)
