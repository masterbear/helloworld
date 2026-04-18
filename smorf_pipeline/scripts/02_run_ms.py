#!/usr/bin/env python
"""Generate custom smORF MS database and run the search engine."""
import argparse
import glob
import yaml
from pathlib import Path

from smorf.io import iter_transcripts, read_fasta, splice_mrna
from smorf.orf import enumerate_orfs
from smorf.ms import build_database, run_search


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--species", required=True)
    ap.add_argument("--canonical-proteome", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    sp_cfg = cfg["species"][args.species]
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)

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

    db = build_database(args.canonical_proteome, candidate_orfs, out / "smorf_db.fa")
    raw_files = glob.glob(sp_cfg["ms_raw"])
    hits = run_search(raw_files, db, out, engine=cfg["ms"]["engine"], fdr=cfg["ms"]["fdr"])

    import pandas as pd
    pd.DataFrame([h.__dict__ for h in hits]).to_csv(out / "ms_hits.tsv", sep="\t", index=False)


if __name__ == "__main__":
    main()
