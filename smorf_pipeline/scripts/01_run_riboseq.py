#!/usr/bin/env python
"""Run Ribo-seq ORF calling per species from the config."""
import argparse
import yaml
from pathlib import Path

from smorf.riboseq import call_translated_orfs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--species", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    sp = cfg["species"][args.species]
    tool = cfg["riboseq"]["tool"]

    orfs = call_translated_orfs(
        bam=sp["riboseq_bam"],
        genome_fa=sp["genome"],
        gtf=sp["gtf"],
        out_dir=args.out,
        tool=tool,
        min_periodicity=cfg["riboseq"]["min_periodicity"],
        min_rpkm=cfg["riboseq"]["min_rpkm"],
    )
    import pandas as pd
    pd.DataFrame([o.__dict__ for o in orfs]).to_csv(
        Path(args.out) / "translated_orfs.tsv", sep="\t", index=False)


if __name__ == "__main__":
    main()
