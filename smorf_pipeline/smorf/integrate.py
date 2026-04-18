"""Integrate Ribo-seq and MS evidence into a labeled dataset.

Output schema (one row per ORF):
  species, tx_id, orf_key, start, end, frame, start_codon, aa_len, protein,
  label (1 strong, 0 negative), weight (float), ribo (bool), ms (bool).

`weak positives` (Ribo-only) are labeled 1 with weight < 1.0 (config).
"""
from __future__ import annotations

import random
from dataclasses import asdict
from typing import Iterable

import pandas as pd

from .orf import ORF
from .riboseq import TranslatedORF
from .ms import PeptideHit


def build_labeled_dataset(
    species: str,
    candidate_orfs: Iterable[ORF],
    translated: Iterable[TranslatedORF],
    ms_hits: Iterable[PeptideHit],
    *,
    weak_positive_weight: float = 0.5,
    negatives_per_positive: int = 3,
    seed: int = 42,
) -> pd.DataFrame:
    ribo_keys = {_orf_key(t.tx_id, t.start, t.end, t.frame) for t in translated}
    ms_keys = {h.orf_key for h in ms_hits}

    rows = []
    strong_pos: list[dict] = []
    weak_pos: list[dict] = []
    candidate_negatives: list[dict] = []

    for orf in candidate_orfs:
        key = _orf_key(orf.tx_id, orf.start, orf.end, orf.frame)
        ribo = key in ribo_keys
        ms = key in ms_keys
        base = {
            **asdict(orf),
            "species": species,
            "orf_key": key,
            "ribo": ribo,
            "ms": ms,
        }
        if ribo and ms:
            strong_pos.append({**base, "label": 1, "weight": 1.0})
        elif ribo:
            weak_pos.append({**base, "label": 1, "weight": weak_positive_weight})
        elif not ms:
            candidate_negatives.append({**base, "label": 0, "weight": 1.0})
        # ORFs with MS but no Ribo: ambiguous; drop from labeled set.

    rng = random.Random(seed)
    n_pos = len(strong_pos) + len(weak_pos)
    n_neg = min(len(candidate_negatives), negatives_per_positive * n_pos)
    rng.shuffle(candidate_negatives)
    rows = strong_pos + weak_pos + candidate_negatives[:n_neg]
    return pd.DataFrame(rows)


def _orf_key(tx_id: str, start: int, end: int, frame: int) -> str:
    return f"{tx_id}:{start}:{end}:{frame}"
