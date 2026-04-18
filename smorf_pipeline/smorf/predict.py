"""Apply a trained model to a new species that lacks Ribo-seq / MS.

Steps:
  1. Enumerate candidate ORFs from the species' transcriptome.
  2. Compute the same tabular + embedding features used at training.
  3. Score with the model; sort by probability.
  4. Optional post-filter (AlphaFold pLDDT, signal peptide, homology).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .io import iter_transcripts, read_fasta, splice_mrna
from .orf import enumerate_orfs
from .features import sequence_features


def predict_species(
    genome_fa: str | Path,
    gtf: str | Path,
    model,
    feature_cols: list[str],
    *,
    min_aa: int = 10,
    max_aa: int = 100,
    start_codons=("ATG",),
    score_threshold: float = 0.7,
    embed_fn=None,
    embed_cols: list[str] | None = None,
) -> pd.DataFrame:
    genome = read_fasta(genome_fa)
    rows = []
    orfs_for_embed = []
    for tx in iter_transcripts(gtf):
        mrna = splice_mrna(tx, genome)
        for orf in enumerate_orfs(mrna, tx.tx_id, start_codons, min_aa, max_aa):
            feats = sequence_features(orf, mrna)
            feats.update({
                "species": "target",
                "tx_id": tx.tx_id,
                "orf_key": f"{tx.tx_id}:{orf.start}:{orf.end}:{orf.frame}",
                "start": orf.start, "end": orf.end, "frame": orf.frame,
                "start_codon": orf.start_codon, "aa_len": orf.aa_len,
                "protein": orf.protein,
            })
            rows.append(feats)
            orfs_for_embed.append(orf.protein)

    df = pd.DataFrame(rows)
    X = df[feature_cols].to_numpy(dtype=np.float32)

    if embed_fn is not None and embed_cols:
        emb = embed_fn(orfs_for_embed)
        emb_df = pd.DataFrame(emb, columns=embed_cols, index=df.index)
        df = pd.concat([df, emb_df], axis=1)
        X = df[feature_cols + embed_cols].to_numpy(dtype=np.float32)

    df["score"] = model.predict_proba(X)[:, 1]
    df = df.sort_values("score", ascending=False)
    df["pass_threshold"] = df["score"] >= score_threshold
    return df
