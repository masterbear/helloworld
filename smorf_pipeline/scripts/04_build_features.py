#!/usr/bin/env python
"""Build tabular + embedding feature matrices for the labeled set."""
import argparse
import yaml
from pathlib import Path

import numpy as np
import pandas as pd

from smorf.io import iter_transcripts, read_fasta, splice_mrna
from smorf.orf import ORF
from smorf.features import sequence_features


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--labeled", required=True, nargs="+",
                    help="per-species labeled parquet files")
    ap.add_argument("--out", required=True)
    ap.add_argument("--with-esm", action="store_true")
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())

    frames = []
    for lp in args.labeled:
        df = pd.read_parquet(lp)
        species = df["species"].iloc[0]
        sp_cfg = cfg["species"][species]
        genome = read_fasta(sp_cfg["genome"])
        mrna_cache: dict[str, str] = {}
        for tx in iter_transcripts(sp_cfg["gtf"]):
            mrna_cache[tx.tx_id] = splice_mrna(tx, genome)
        feats = []
        for row in df.itertuples(index=False):
            orf = ORF(
                tx_id=row.tx_id, start=row.start, end=row.end,
                frame=row.frame, start_codon=row.start_codon,
                aa_len=row.aa_len, protein=row.protein, nt=row.nt,
            )
            feats.append(sequence_features(orf, mrna_cache[row.tx_id]))
        feat_df = pd.DataFrame(feats, index=df.index)
        frames.append(pd.concat([df.reset_index(drop=True),
                                 feat_df.reset_index(drop=True)], axis=1))

    full = pd.concat(frames, ignore_index=True)

    if args.with_esm:
        from smorf.embeddings import embed_proteins
        emb = embed_proteins(full["protein"].tolist(),
                             model_name=cfg["features"]["embeddings"]["protein"])
        emb_cols = [f"esm_{i}" for i in range(emb.shape[1])]
        full = pd.concat([full, pd.DataFrame(emb, columns=emb_cols)], axis=1)

    full.to_parquet(args.out, index=False)
    print(f"features: {full.shape}")


if __name__ == "__main__":
    main()
