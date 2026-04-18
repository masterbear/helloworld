#!/usr/bin/env python
"""Apply a trained model to a new species' genome + GTF."""
import argparse
import pickle
from pathlib import Path

import yaml

from smorf.predict import predict_species


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--model", required=True, help="pickle from 05_train.py")
    ap.add_argument("--genome", required=True)
    ap.add_argument("--gtf", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--with-esm", action="store_true")
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    with open(args.model, "rb") as f:
        bundle = pickle.load(f)

    embed_fn = None
    embed_cols = None
    if args.with_esm:
        from smorf.embeddings import embed_proteins
        model_name = cfg["features"]["embeddings"]["protein"]
        embed_fn = lambda seqs: embed_proteins(seqs, model_name=model_name)
        embed_cols = [c for c in bundle["feature_cols"] if c.startswith("esm_")]

    df = predict_species(
        args.genome, args.gtf, bundle["model"],
        [c for c in bundle["feature_cols"] if not c.startswith("esm_")],
        min_aa=cfg["orf"]["min_aa"],
        max_aa=cfg["orf"]["max_aa"],
        start_codons=cfg["orf"]["start_codons"],
        score_threshold=cfg["predict"]["score_threshold"],
        embed_fn=embed_fn, embed_cols=embed_cols,
    )
    df.to_parquet(args.out, index=False)
    print(f"{len(df)} candidate ORFs scored; "
          f"{df['pass_threshold'].sum()} pass threshold")


if __name__ == "__main__":
    main()
