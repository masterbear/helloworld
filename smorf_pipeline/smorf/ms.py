"""Proteomics search for smORF peptides.

Two database strategies are supported:

  * candidate_smorf: concatenate (i) the annotated proteome with
    (ii) all candidate smORFs from ORF enumeration, then append decoys.
    Much smaller search space than 6-frame -> better FDR control.
  * six_frame: full 6-frame translation of the genome. Use only when
    annotation is unreliable.

After the engine finishes we parse results into `PeptideHit`s and map each
unique peptide back to the ORF(s) it uniquely supports.
"""
from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from .orf import ORF


@dataclass(frozen=True)
class PeptideHit:
    peptide: str          # amino-acid sequence (no mods)
    charge: int
    score: float
    qvalue: float
    tx_id: str            # transcript the peptide maps to (unique support)
    orf_key: str          # orf_id (tx_id:start:end:frame)


def build_database(
    canonical_proteome_fa: str | Path,
    candidate_orfs: Iterable[ORF],
    out_fa: str | Path,
    add_decoy: bool = True,
) -> Path:
    """Write a FASTA combining canonical proteins + candidate smORFs + decoys."""
    out_fa = Path(out_fa)
    with open(out_fa, "w") as w, open(canonical_proteome_fa) as r:
        w.write(r.read())
        for orf in candidate_orfs:
            key = f"smorf|{orf.tx_id}:{orf.start}:{orf.end}:{orf.frame}"
            w.write(f">{key}\n{orf.protein}\n")
        if add_decoy:
            _append_reverse_decoys(out_fa)
    return out_fa


def _append_reverse_decoys(fa: Path) -> None:
    lines = fa.read_text().splitlines()
    with open(fa, "a") as w:
        header = None
        buf: list[str] = []
        for ln in lines:
            if ln.startswith(">"):
                if header is not None:
                    w.write(f">DECOY_{header[1:]}\n{''.join(buf)[::-1]}\n")
                header = ln
                buf = []
            else:
                buf.append(ln)
        if header is not None:
            w.write(f">DECOY_{header[1:]}\n{''.join(buf)[::-1]}\n")


def run_search(
    raw_files: Iterable[str | Path],
    database_fa: str | Path,
    out_dir: str | Path,
    engine: str = "msfragger",
    fdr: float = 0.01,
) -> list[PeptideHit]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if engine == "msfragger":
        return _run_msfragger(raw_files, database_fa, out_dir, fdr)
    if engine == "maxquant":
        return _run_maxquant(raw_files, database_fa, out_dir, fdr)
    raise ValueError(f"unsupported engine: {engine}")


def _run_msfragger(raw_files, database_fa, out_dir: Path, fdr: float):
    # Assumes `fragpipe` CLI on PATH with a prebuilt workflow template.
    subprocess.run(
        ["fragpipe", "--headless",
         "--workflow", "plant_smorf.workflow",
         "--manifest", str(out_dir / "manifest.tsv"),
         "--workdir", str(out_dir),
         "--database", str(database_fa)],
        check=True,
    )
    return list(_parse_fragpipe_psm(out_dir / "psm.tsv", fdr))


def _run_maxquant(raw_files, database_fa, out_dir, fdr):
    raise NotImplementedError("wire up via mqpar.xml template")


def _parse_fragpipe_psm(psm_tsv: Path, fdr: float) -> Iterable[PeptideHit]:
    import csv
    with open(psm_tsv) as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        for row in reader:
            q = float(row.get("PeptideProphet Probability", 0.0))
            if q < 1 - fdr:
                continue
            prot = row["Protein"]
            if not prot.startswith("smorf|"):
                continue  # only collect smORF-unique peptides
            _, coord = prot.split("|", 1)
            tx_id = coord.split(":")[0]
            yield PeptideHit(
                peptide=row["Peptide"],
                charge=int(row["Charge"]),
                score=float(row.get("Hyperscore", 0.0)),
                qvalue=1 - q,
                tx_id=tx_id,
                orf_key=coord,
            )
