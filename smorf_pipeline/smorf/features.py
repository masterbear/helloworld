"""Sequence / codon / Kozak / structural features.

Designed so that each feature is a pure function of (orf, mrna) and can
be computed in parallel. Embedding-based features are in `embeddings.py`
because they require GPU models.
"""
from __future__ import annotations

import math
from collections import Counter
from typing import Iterable

import numpy as np

from .orf import ORF


KD = {  # Kyte-Doolittle hydrophobicity
    "A": 1.8, "R": -4.5, "N": -3.5, "D": -3.5, "C": 2.5,
    "E": -3.5, "Q": -3.5, "G": -0.4, "H": -3.2, "I": 4.5,
    "L": 3.8, "K": -3.9, "M": 1.9, "F": 2.8, "P": -1.6,
    "S": -0.8, "T": -0.7, "W": -0.9, "Y": -1.3, "V": 4.2,
}

# Reference Kozak plant consensus: aAcaAUGGCg (Joshi 1997 style). Use a PWM
# computed from canonical CDS starts at runtime; this is a sane default.
PLANT_KOZAK_PWM = {
    -6: {"A": 0.3, "C": 0.2, "G": 0.2, "T": 0.3},
    -5: {"A": 0.5, "C": 0.2, "G": 0.15, "T": 0.15},
    -4: {"A": 0.6, "C": 0.15, "G": 0.15, "T": 0.1},
    -3: {"A": 0.7, "C": 0.1, "G": 0.15, "T": 0.05},
    -2: {"A": 0.4, "C": 0.3, "G": 0.2, "T": 0.1},
    -1: {"A": 0.3, "C": 0.3, "G": 0.2, "T": 0.2},
    # 0..2 is ATG itself, skipped
    3: {"A": 0.2, "C": 0.2, "G": 0.5, "T": 0.1},
    4: {"A": 0.3, "C": 0.3, "G": 0.2, "T": 0.2},
}


def sequence_features(orf: ORF, mrna: str) -> dict[str, float]:
    prot = orf.protein.rstrip("*")
    feats: dict[str, float] = {
        "aa_len": len(prot),
        "start_codon_is_atg": 1.0 if orf.start_codon == "ATG" else 0.0,
        "gc_nt": _gc(orf.nt),
        "gc3": _gc3(orf.nt),
        "mean_hydro": float(np.mean([KD.get(a, 0.0) for a in prot])) if prot else 0.0,
        "frac_hydrophobic": sum(KD.get(a, 0.0) > 0 for a in prot) / max(len(prot), 1),
        "frac_aromatic": sum(a in "FWY" for a in prot) / max(len(prot), 1),
        "frac_charged": sum(a in "DEKR" for a in prot) / max(len(prot), 1),
        "pI": _isoelectric_point(prot),
        "kozak_score": _kozak_score(mrna, orf.start),
        "utr5_len": orf.start,
        "utr3_len": max(len(mrna) - orf.end, 0),
    }
    feats.update(_codon_features(orf.nt))
    return feats


def _gc(nt: str) -> float:
    if not nt:
        return 0.0
    return sum(1 for c in nt if c in "GC") / len(nt)


def _gc3(nt: str) -> float:
    third = nt[2::3]
    return _gc(third)


def _kozak_score(mrna: str, start: int) -> float:
    score = 0.0
    for pos, pwm in PLANT_KOZAK_PWM.items():
        i = start + pos
        if 0 <= i < len(mrna):
            score += math.log(pwm.get(mrna[i], 0.01) / 0.25 + 1e-9)
    return score


def _codon_features(nt: str) -> dict[str, float]:
    """Relative synonymous codon usage collapsed to a few summary stats.
    Raw per-codon frequencies would inflate feature count and leak species
    codon bias; we emit summary statistics instead.
    """
    codons = [nt[i : i + 3] for i in range(0, len(nt) - 2, 3)]
    counts = Counter(codons)
    total = max(sum(counts.values()), 1)
    # effective number of codons (Wright's Nc), approximated
    freqs = np.array([c / total for c in counts.values()])
    entropy = float(-np.sum(freqs * np.log2(freqs + 1e-12)))
    return {"codon_entropy": entropy, "n_codons": float(total)}


# Very rough pI via bisection over classical pKa table.
_PKA = {"D": 3.65, "E": 4.25, "C": 8.33, "Y": 10.07, "H": 6.0,
        "K": 10.53, "R": 12.48, "N_term": 9.0, "C_term": 2.0}


def _isoelectric_point(prot: str) -> float:
    if not prot:
        return 7.0
    lo, hi = 0.0, 14.0
    for _ in range(50):
        mid = (lo + hi) / 2
        if _net_charge(prot, mid) > 0:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def _net_charge(prot: str, pH: float) -> float:
    pos = 1 / (1 + 10 ** (pH - _PKA["N_term"]))
    pos += sum(1 / (1 + 10 ** (pH - _PKA["K"])) for a in prot if a == "K")
    pos += sum(1 / (1 + 10 ** (pH - _PKA["R"])) for a in prot if a == "R")
    pos += sum(1 / (1 + 10 ** (pH - _PKA["H"])) for a in prot if a == "H")
    neg = 1 / (1 + 10 ** (_PKA["C_term"] - pH))
    neg += sum(1 / (1 + 10 ** (_PKA["D"] - pH)) for a in prot if a == "D")
    neg += sum(1 / (1 + 10 ** (_PKA["E"] - pH)) for a in prot if a == "E")
    neg += sum(1 / (1 + 10 ** (_PKA["C"] - pH)) for a in prot if a == "C")
    neg += sum(1 / (1 + 10 ** (_PKA["Y"] - pH)) for a in prot if a == "Y")
    return pos - neg


def batch_features(orfs: Iterable[ORF], mrna_by_tx: dict[str, str]) -> list[dict]:
    return [sequence_features(o, mrna_by_tx[o.tx_id]) for o in orfs]
