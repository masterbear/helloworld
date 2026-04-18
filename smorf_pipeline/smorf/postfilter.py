"""Post-prediction filters. Each returns a boolean Series aligned to df.

All filters are optional; wire them in after the model scores so the
threshold is decoupled from the filter stack.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd


def alphafold_plddt_filter(df: pd.DataFrame, plddt_tsv: str | Path,
                           min_plddt: float = 60.0) -> pd.Series:
    plddt = pd.read_csv(plddt_tsv, sep="\t").set_index("orf_key")["plddt"]
    return df["orf_key"].map(plddt).fillna(0) >= min_plddt


def signal_peptide_filter(df: pd.DataFrame, signalp_tsv: str | Path) -> pd.Series:
    sp = pd.read_csv(signalp_tsv, sep="\t").set_index("orf_key")["has_sp"]
    return df["orf_key"].map(sp).fillna(False).astype(bool)


def conservation_filter(df: pd.DataFrame, homolog_tsv: str | Path,
                        min_hits: int = 1) -> pd.Series:
    h = pd.read_csv(homolog_tsv, sep="\t").set_index("orf_key")["n_homologs"]
    return df["orf_key"].map(h).fillna(0) >= min_hits
