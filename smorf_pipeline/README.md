# smORF Pipeline: cross-species plant small peptide discovery

A modular pipeline to:
1. Identify translated small ORFs (smORFs, <=100 aa) in **maize, Arabidopsis, rice**
   using Ribo-seq (periodicity + ORF calling) and MS (peptide-level) evidence.
2. Train a cross-species classifier on the resulting high-confidence set.
3. Predict smORFs in target species that lack Ribo-seq / MS data.

## Pipeline stages

```
          maize / rice / Arabidopsis
                       |
   +-------------------+--------------------+
   |                                        |
(01) riboseq                           (02) ms_search
   RPF QC, 3-nt periodicity,           6-frame DB or smORF DB,
   RiboCode / RiboTISH ORF calling     MSFragger/MaxQuant FDR<=1%
   |                                        |
   +------------+-----(03) integrate--------+
                |  Ribo  AND  MS  -> strong positives
                |  Ribo  only     -> weak positives (downweighted)
                |  no evidence    -> negatives
                v
         (04) features
           seq + codon + Kozak + RNA fold +
           ESM2 / ProtT5 embedding (protein)
           NT / RNA-FM embedding (transcript context)
                |
                v
         (05) train
           LightGBM baseline + ESM-fine-tune head
           Leave-one-species-out CV  <-- real generalization test
                |
                v
         (06) predict
           enumerate ORFs in target species transcriptome,
           score + rank, post-filter (AlphaFold pLDDT, signal peptide, homology)
```

## Layout

```
smorf_pipeline/
  config/                 # YAML configs per species / run
    default.yaml
  smorf/
    __init__.py
    io.py                 # fasta / gtf / bam helpers
    orf.py                # ORF enumeration (ATG + near-cognate)
    riboseq.py            # periodicity, RiboCode/RiboTISH wrapper
    ms.py                 # MS DB generation + result parsing
    integrate.py          # build labeled dataset from evidence
    features.py           # sequence + codon + Kozak + structural features
    embeddings.py         # ESM2 / ProtT5 / NT hooks
    model.py              # LightGBM + torch heads
    train.py              # LOSO CV training loop
    predict.py            # apply to new species
    postfilter.py         # AlphaFold + signalP + homology
    utils.py
  scripts/                # CLI entrypoints per stage
    01_run_riboseq.py
    02_run_ms.py
    03_integrate.py
    04_build_features.py
    05_train.py
    06_predict.py
  tests/
    test_orf.py
    test_features.py
```

## Notes on cross-species generalization
- Use **leave-one-species-out** CV for the headline metric. Random k-fold
  overestimates because sequence homology leaks across folds.
- Prefer features that are comparable across species: codon **relative**
  frequencies, ESM embeddings (species-agnostic), hydrophobicity, pI.
- Avoid leakage of PhyloCSF / conservation if the target species lacks
  a close reference.
- Report PR-AUC (class imbalance: translated smORFs are rare vs. all ORFs).
