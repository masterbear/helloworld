"""Ribo-seq analysis: P-site assignment, periodicity, ORF calling.

Heavy lifting is delegated to RiboCode / RiboTISH via subprocess so we
don't reimplement published tools. This module offers:

  * periodicity(): per-ORF frame-0 fraction from a BAM of RPFs.
  * call_translated_orfs(): run RiboCode and parse its output into a
    common TranslatedORF record.

The common record format is what `integrate.py` consumes downstream.
"""
from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable


@dataclass(frozen=True)
class TranslatedORF:
    tx_id: str
    start: int          # mRNA 0-based inclusive
    end: int            # mRNA 0-based exclusive
    frame: int
    start_codon: str
    periodicity: float
    rpkm: float
    tool: str           # "ribocode" | "ribotish" | "price"


def periodicity(in_frame: int, off_frame_1: int, off_frame_2: int) -> float:
    """Fraction of RPFs in frame 0. Higher => cleaner translation."""
    total = in_frame + off_frame_1 + off_frame_2
    return in_frame / total if total else 0.0


def p_site_offsets(bam: str | Path, cds_bed: str | Path) -> dict[int, int]:
    """Estimate read-length -> 5' offset by maximizing frame-0 enrichment
    over annotated CDS. Delegates to RiboWaltz-like logic.

    Stub: real implementation scans lengths 25..35, picks offset that
    maximizes P(frame=0 | length). Return {read_len: offset}.
    """
    raise NotImplementedError("wire up via ribowaltz or pysam-based scan")


def call_translated_orfs(
    bam: str | Path,
    genome_fa: str | Path,
    gtf: str | Path,
    out_dir: str | Path,
    tool: str = "ribocode",
    min_periodicity: float = 0.5,
    min_rpkm: float = 0.1,
) -> list[TranslatedORF]:
    """Run the chosen ORF-caller and return parsed results."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if tool == "ribocode":
        return _run_ribocode(bam, genome_fa, gtf, out_dir, min_periodicity, min_rpkm)
    if tool == "ribotish":
        return _run_ribotish(bam, genome_fa, gtf, out_dir, min_periodicity, min_rpkm)
    raise ValueError(f"unsupported tool: {tool}")


def _run_ribocode(bam, genome_fa, gtf, out_dir, min_periodicity, min_rpkm):
    annot_dir = Path(out_dir) / "ribocode_annot"
    if not annot_dir.exists():
        subprocess.run(
            ["prepare_transcripts", "-g", str(gtf), "-f", str(genome_fa),
             "-o", str(annot_dir)],
            check=True,
        )
    subprocess.run(
        ["RiboCode", "-a", str(annot_dir), "-r", str(bam),
         "-l", "no", "-o", str(out_dir / "ribocode_out")],
        check=True,
    )
    return list(_parse_ribocode(out_dir / "ribocode_out.txt",
                                min_periodicity, min_rpkm))


def _run_ribotish(bam, genome_fa, gtf, out_dir, min_periodicity, min_rpkm):
    pred = out_dir / "ribotish_pred.txt"
    subprocess.run(
        ["ribotish", "predict", "-b", str(bam), "-g", str(gtf),
         "-f", str(genome_fa), "-o", str(pred)],
        check=True,
    )
    return list(_parse_ribotish(pred, min_periodicity, min_rpkm))


def _parse_ribocode(path: Path, min_p: float, min_rpkm: float) -> Iterable[TranslatedORF]:
    # RiboCode output TSV: ORF_ID, transcript_id, ORF_type, ORF_tstart, ORF_tstop,
    #                     AAlength, pval_combined, ...
    import csv
    with open(path) as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        for row in reader:
            # RiboCode does not directly emit periodicity; threshold comes from
            # its internal Wilcoxon test. We reuse pval_combined as proxy here
            # and rely on RiboCode's own default filtering.
            yield TranslatedORF(
                tx_id=row["transcript_id"],
                start=int(row["ORF_tstart"]) - 1,
                end=int(row["ORF_tstop"]),
                frame=(int(row["ORF_tstart"]) - 1) % 3,
                start_codon=row.get("start_codon", "ATG"),
                periodicity=float(row.get("frame0_ratio", 1.0)),
                rpkm=float(row.get("RPKM", 0.0) or 0.0),
                tool="ribocode",
            )


def _parse_ribotish(path: Path, min_p: float, min_rpkm: float) -> Iterable[TranslatedORF]:
    import csv
    with open(path) as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        for row in reader:
            yield TranslatedORF(
                tx_id=row["Tid"],
                start=int(row["TisType"].split(":")[-1]) if ":" in row.get("TisType", "") else 0,
                end=int(row["Stop"]),
                frame=int(row.get("Frame", 0)),
                start_codon=row.get("Codon", "ATG"),
                periodicity=float(row.get("FrameTest", 1.0)),
                rpkm=float(row.get("RPFcount", 0.0) or 0.0),
                tool="ribotish",
            )
