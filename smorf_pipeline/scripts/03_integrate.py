#!/usr/bin/env python
"""Integrate Ribo-seq + MS evidence into a labeled dataset."""
import argparse
import yaml
from pathlib import Path

import pandas as pd

from smorf.io import iter_transcripts, read_fasta, splice_mrna
from smorf.orf import enumerate_orfs
from smorf.integrate import build_labeled_dataset
from smorf.riboseq import TranslatedORF
from smorf.ms import PeptideHit


def _load_translated(path):
    df = pd.read_csv(path, sep="\t")
    return [TranslatedORF(**row) for row in df.to_dict("records")]


def _load_ms(path):
    df = pd.read_csv(path, sep="\t")
    return [PeptideHit(**row) for row in df.to_dict("records")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--species", required=True)
    ap.add_argument("--riboseq-tsv", required=True)
    ap.add_argument("--ms-tsv", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    sp_cfg = cfg["species"][args.species]

    genome = read_fasta(sp_cfg["genome"])
    candidate_orfs = []
    for tx in iter_transcripts(sp_cfg["gtf"]):
        mrna = splice_mrna(tx, genome)
        candidate_orfs.extend(enumerate_orfs(
            mrna, tx.tx_id,
            start_codons=cfg["orf"]["start_codons"],
            min_aa=cfg["orf"]["min_aa"],
            max_aa=cfg["orf"]["max_aa"],
        ))

    df = build_labeled_dataset(
        args.species,
        candidate_orfs,
        _load_translated(args.riboseq_tsv),
        _load_ms(args.ms_tsv),
        weak_positive_weight=cfg["integrate"]["weak_weight"],
        negatives_per_positive=cfg["integrate"]["negative_positive_ratio"],
    )
    df.to_parquet(args.out, index=False)
    print(f"wrote {len(df)} rows to {args.out}")


if __name__ == "__main__":
    main()
