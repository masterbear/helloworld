"""ORF enumeration on spliced mRNA.

An ORF is represented in transcript (mRNA) coordinates. Conversion back to
genome coords is done in `integrate.py` when building the labeled dataset.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable


STOP_CODONS = frozenset({"TAA", "TAG", "TGA"})


@dataclass(frozen=True)
class ORF:
    tx_id: str
    start: int          # 0-based, inclusive, mRNA coord
    end: int            # 0-based, exclusive, mRNA coord (past stop)
    frame: int          # 0, 1, 2
    start_codon: str
    aa_len: int
    protein: str
    nt: str


def enumerate_orfs(
    mrna: str,
    tx_id: str,
    start_codons: Iterable[str] = ("ATG",),
    min_aa: int = 10,
    max_aa: int = 100,
    require_stop: bool = True,
) -> list[ORF]:
    """Enumerate candidate ORFs in all three frames.

    For each start codon occurrence, scan forward in-frame until the first
    stop codon. Keep ORFs whose peptide length falls in [min_aa, max_aa].
    """
    starts = {c.upper() for c in start_codons}
    orfs: list[ORF] = []
    n = len(mrna)
    for frame in (0, 1, 2):
        i = frame
        while i + 3 <= n:
            codon = mrna[i : i + 3]
            if codon in starts:
                orf = _extend(mrna, i, frame, require_stop)
                if orf is not None:
                    prot_end, has_stop = orf
                    aa_len = (prot_end - i) // 3
                    if min_aa <= aa_len <= max_aa:
                        nt = mrna[i : prot_end + (3 if has_stop else 0)]
                        orfs.append(
                            ORF(
                                tx_id=tx_id,
                                start=i,
                                end=prot_end + (3 if has_stop else 0),
                                frame=frame,
                                start_codon=codon,
                                aa_len=aa_len,
                                protein=_translate(mrna[i:prot_end]),
                                nt=nt,
                            )
                        )
                    # skip past this start to the next codon in-frame
            i += 3
    return orfs


def _extend(mrna: str, start: int, frame: int, require_stop: bool):
    """Return (protein_end_exclusive, has_stop) or None if no stop and required."""
    n = len(mrna)
    i = start
    while i + 3 <= n:
        codon = mrna[i : i + 3]
        if codon in STOP_CODONS:
            return i, True
        i += 3
    if require_stop:
        return None
    return i, False


_CODON_TABLE = {
    "TTT": "F", "TTC": "F", "TTA": "L", "TTG": "L",
    "CTT": "L", "CTC": "L", "CTA": "L", "CTG": "L",
    "ATT": "I", "ATC": "I", "ATA": "I", "ATG": "M",
    "GTT": "V", "GTC": "V", "GTA": "V", "GTG": "V",
    "TCT": "S", "TCC": "S", "TCA": "S", "TCG": "S",
    "CCT": "P", "CCC": "P", "CCA": "P", "CCG": "P",
    "ACT": "T", "ACC": "T", "ACA": "T", "ACG": "T",
    "GCT": "A", "GCC": "A", "GCA": "A", "GCG": "A",
    "TAT": "Y", "TAC": "Y", "TAA": "*", "TAG": "*",
    "CAT": "H", "CAC": "H", "CAA": "Q", "CAG": "Q",
    "AAT": "N", "AAC": "N", "AAA": "K", "AAG": "K",
    "GAT": "D", "GAC": "D", "GAA": "E", "GAG": "E",
    "TGT": "C", "TGC": "C", "TGA": "*", "TGG": "W",
    "CGT": "R", "CGC": "R", "CGA": "R", "CGG": "R",
    "AGT": "S", "AGC": "S", "AGA": "R", "AGG": "R",
    "GGT": "G", "GGC": "G", "GGA": "G", "GGG": "G",
}


def _translate(nt: str) -> str:
    out = []
    for i in range(0, len(nt) - len(nt) % 3, 3):
        out.append(_CODON_TABLE.get(nt[i : i + 3], "X"))
    return "".join(out)
