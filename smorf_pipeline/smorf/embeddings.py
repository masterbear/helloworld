"""Protein / transcript language-model embeddings.

Lazy-loaded so CPU-only installs still work for the rest of the pipeline.
Keep the interface tiny: `embed_proteins(seqs)` returns a (N, D) ndarray.
"""
from __future__ import annotations

from functools import lru_cache
from typing import Sequence

import numpy as np


@lru_cache(maxsize=2)
def _load_esm(model_name: str):
    import torch
    from transformers import AutoModel, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(f"facebook/{model_name}")
    model = AutoModel.from_pretrained(f"facebook/{model_name}")
    model.eval()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    return tok, model, device


def embed_proteins(
    seqs: Sequence[str],
    model_name: str = "esm2_t12_35M_UR50D",
    batch_size: int = 16,
    pool: str = "mean",
) -> np.ndarray:
    """Mean- or CLS-pooled per-sequence embeddings.

    For smORFs (<=100 aa) the sequences are short; batch_size can be large.
    """
    import torch

    tok, model, device = _load_esm(model_name)
    out = []
    with torch.no_grad():
        for i in range(0, len(seqs), batch_size):
            batch = list(seqs[i : i + batch_size])
            enc = tok(batch, padding=True, return_tensors="pt").to(device)
            h = model(**enc).last_hidden_state  # (B, L, D)
            mask = enc["attention_mask"].unsqueeze(-1).float()
            if pool == "mean":
                v = (h * mask).sum(1) / mask.sum(1).clamp(min=1)
            elif pool == "cls":
                v = h[:, 0]
            else:
                raise ValueError(pool)
            out.append(v.cpu().numpy())
    return np.concatenate(out, axis=0)


def embed_transcripts(
    seqs: Sequence[str],
    model_name: str = "InstaDeepAI/nucleotide-transformer-v2-100m-multi-species",
    batch_size: int = 4,
    context_window: int = 1000,
) -> np.ndarray:
    """Optional nucleotide-level context embedding. Trims/pads to window."""
    import torch
    from transformers import AutoModel, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    model = AutoModel.from_pretrained(model_name, trust_remote_code=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device).eval()

    trimmed = [s[:context_window].ljust(context_window, "N") for s in seqs]
    out = []
    with torch.no_grad():
        for i in range(0, len(trimmed), batch_size):
            enc = tok(trimmed[i : i + batch_size], return_tensors="pt",
                      padding=True, truncation=True).to(device)
            h = model(**enc).last_hidden_state
            v = h.mean(dim=1)
            out.append(v.cpu().numpy())
    return np.concatenate(out, axis=0)
