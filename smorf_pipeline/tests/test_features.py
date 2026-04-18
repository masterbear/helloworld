from smorf.orf import ORF
from smorf.features import sequence_features


def _orf(protein="MAAAAAAAAAA", nt=None):
    nt = nt or ("ATG" + "GCT" * (len(protein) - 1) + "TAA")
    return ORF(
        tx_id="t1", start=10, end=10 + len(nt), frame=1,
        start_codon="ATG", aa_len=len(protein), protein=protein, nt=nt,
    )


def test_sequence_features_shape():
    mrna = "A" * 10 + "ATG" + "GCT" * 10 + "TAA" + "A" * 50
    feats = sequence_features(_orf(protein="M" + "A" * 10), mrna)
    expected = {"aa_len", "gc_nt", "gc3", "mean_hydro", "frac_hydrophobic",
                "frac_aromatic", "frac_charged", "pI", "kozak_score",
                "utr5_len", "utr3_len", "codon_entropy", "n_codons",
                "start_codon_is_atg"}
    assert expected.issubset(feats.keys())
    assert feats["aa_len"] == 11
    assert feats["start_codon_is_atg"] == 1.0


def test_pI_range():
    feats = sequence_features(_orf(protein="KKKKKKKKKK"), "A" * 100)
    assert feats["pI"] > 9
