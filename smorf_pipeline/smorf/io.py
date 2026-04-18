"""I/O helpers for FASTA, GTF, BAM. Thin wrappers so the rest of the
pipeline can be unit-tested without those heavy deps installed.

External deps (loaded lazily): pyfaidx, pysam, gffutils.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterator


@dataclass(frozen=True)
class Transcript:
    tx_id: str
    gene_id: str
    chrom: str
    strand: str
    exons: tuple[tuple[int, int], ...]  # 1-based inclusive, genome coords
    cds: tuple[tuple[int, int], ...] | None


def read_fasta(path: str | Path) -> dict[str, str]:
    from pyfaidx import Fasta
    fa = Fasta(str(path), as_raw=True, sequence_always_upper=True)
    return {k: str(fa[k][:]) for k in fa.keys()}


def iter_transcripts(gtf: str | Path) -> Iterator[Transcript]:
    """Yield Transcript records from a GTF. Exons sorted by genome coord."""
    import gffutils
    db_path = str(gtf) + ".db"
    if not Path(db_path).exists():
        gffutils.create_db(str(gtf), db_path, force=False, keep_order=True,
                           disable_infer_genes=True, disable_infer_transcripts=True)
    db = gffutils.FeatureDB(db_path)
    for tx in db.features_of_type("transcript"):
        exons = sorted(
            ((e.start, e.end) for e in db.children(tx, featuretype="exon")),
            key=lambda x: x[0],
        )
        cds = sorted(
            ((c.start, c.end) for c in db.children(tx, featuretype="CDS")),
            key=lambda x: x[0],
        ) or None
        yield Transcript(
            tx_id=tx.id,
            gene_id=tx.attributes.get("gene_id", [""])[0],
            chrom=tx.seqid,
            strand=tx.strand,
            exons=tuple(exons),
            cds=tuple(cds) if cds else None,
        )


def splice_mrna(tx: Transcript, genome: dict[str, str]) -> str:
    """Return spliced mRNA sequence (5'->3')."""
    chrom = genome[tx.chrom]
    seq = "".join(chrom[s - 1 : e] for s, e in tx.exons)
    if tx.strand == "-":
        seq = _revcomp(seq)
    return seq


_COMPL = str.maketrans("ACGTNacgtn", "TGCANtgcan")


def _revcomp(s: str) -> str:
    return s.translate(_COMPL)[::-1]
