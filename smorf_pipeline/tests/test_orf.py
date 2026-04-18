from smorf.orf import enumerate_orfs, _translate


def test_simple_orf():
    # ATG + (GCT)*11 Ala + TAA stop -> 12 aa ORF
    mrna = "CC" + "ATG" + "GCT" * 11 + "TAA" + "GG"
    orfs = enumerate_orfs(mrna, "t1", start_codons=["ATG"], min_aa=10, max_aa=100)
    assert any(o.aa_len == 12 and o.protein.startswith("MAAA") for o in orfs)


def test_frame_filter():
    mrna = "ATG" + "GCT" * 20 + "TAA"  # 21 aa
    orfs = enumerate_orfs(mrna, "t1", start_codons=["ATG"], min_aa=10, max_aa=15)
    assert all(o.aa_len <= 15 for o in orfs)  # filtered out


def test_near_cognate():
    mrna = "GG" + "CTG" + "GCT" * 11 + "TGA"
    orfs = enumerate_orfs(mrna, "t1", start_codons=["ATG", "CTG"],
                          min_aa=10, max_aa=100)
    assert any(o.start_codon == "CTG" for o in orfs)


def test_translate():
    assert _translate("ATGGCTTAA") == "MA*"
