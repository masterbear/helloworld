from smorf.orf import ORF
from smorf.riboseq import TranslatedORF
from smorf.ms import PeptideHit
from smorf.integrate import build_labeled_dataset


def _orf(tx, s, e, frame=0, prot="MAAAAAAAAA"):
    return ORF(tx_id=tx, start=s, end=e, frame=frame, start_codon="ATG",
               aa_len=len(prot), protein=prot, nt="ATG" + "GCT" * (len(prot) - 1) + "TAA")


def test_strong_weak_negative():
    orfs = [_orf("t1", 0, 33), _orf("t2", 0, 33), _orf("t3", 0, 33), _orf("t4", 0, 33)]
    trans = [
        TranslatedORF("t1", 0, 33, 0, "ATG", 0.9, 10.0, "ribocode"),
        TranslatedORF("t2", 0, 33, 0, "ATG", 0.9, 10.0, "ribocode"),
    ]
    ms = [PeptideHit("MAAA", 2, 20.0, 0.005, "t1", "t1:0:33:0")]

    df = build_labeled_dataset("maize", orfs, trans, ms,
                               weak_positive_weight=0.5,
                               negatives_per_positive=3, seed=1)
    t1 = df[df.orf_key == "t1:0:33:0"].iloc[0]
    t2 = df[df.orf_key == "t2:0:33:0"].iloc[0]
    assert t1.label == 1 and t1.weight == 1.0
    assert t2.label == 1 and t2.weight == 0.5
    negs = df[df.label == 0]
    assert len(negs) >= 1
