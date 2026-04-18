#!/usr/bin/env python
"""Train classifier with leave-one-species-out CV."""
import argparse
import pickle
from pathlib import Path

import pandas as pd
import yaml

from smorf.model import LGBMModel, EsmHeadModel
from smorf.train import loso_cv, save_reports


EXCLUDE = {"species", "tx_id", "orf_key", "start", "end", "frame",
           "start_codon", "protein", "nt", "label", "weight", "ribo", "ms"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--features", required=True, help="parquet from 04_build_features.py")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--model", choices=["lgbm", "mlp"], default="lgbm")
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_parquet(args.features)
    feature_cols = [c for c in df.columns if c not in EXCLUDE and df[c].dtype != object]

    def factory():
        if args.model == "lgbm":
            return LGBMModel(
                n_estimators=cfg["train"]["n_estimators"],
                early_stopping_rounds=cfg["train"]["early_stopping_rounds"],
            )
        return EsmHeadModel()

    reports, final = loso_cv(df, feature_cols, factory)
    save_reports(reports, out_dir / "loso_report.tsv")
    for r in reports:
        print(f"held-out={r.held_out_species}  PR-AUC={r.pr_auc:.3f}  ROC-AUC={r.roc_auc:.3f}"
              f"  n_train={r.n_train}  n_test={r.n_test}  pos={r.n_test_pos}")

    with open(out_dir / "model.pkl", "wb") as f:
        pickle.dump({"model": final, "feature_cols": feature_cols}, f)


if __name__ == "__main__":
    main()
