from src.retriever import expand_context


SYNTHETIC_CHUNKS = [
    {
        "citation": "29 CFR 1910.147(c)",
        "text": "General energy control requirements:",
    },
    {
        "citation": "29 CFR 1910.147(c)(1)",
        "text": "Energy control program.",
    },
    {
        "citation": "29 CFR 1910.147(c)(2)",
        "text": "Lockout/tagout:",
    },
    {
        "citation": "29 CFR 1910.147(c)(2)(i)",
        "text": "If an energy isolating device is not capable of being locked out, tagout shall be used.",
    },
    {
        "citation": "29 CFR 1910.147(c)(2)(ii)",
        "text": "If an energy isolating device is capable of being locked out, lockout shall be used.",
    },
    {
        "citation": "29 CFR 1910.147(c)(3)",
        "text": "Full employee protection.",
    },
]


def test_empty_retrieval_stays_empty():
    assert expand_context([], SYNTHETIC_CHUNKS) == []


def test_expands_parent_siblings_and_children():
    hit = [SYNTHETIC_CHUNKS[2]]  # 29 CFR 1910.147(c)(2) (ends with ":")
    expanded = expand_context(hit, SYNTHETIC_CHUNKS, max_chunks=12)
    citations = [c["citation"] for c in expanded]

    # Original hit first
    assert citations[0] == "29 CFR 1910.147(c)(2)"
    # Parent included
    assert "29 CFR 1910.147(c)" in citations
    # Siblings included
    assert "29 CFR 1910.147(c)(1)" in citations
    assert "29 CFR 1910.147(c)(3)" in citations
    # Children included because text ends with ":"
    assert "29 CFR 1910.147(c)(2)(i)" in citations
    assert "29 CFR 1910.147(c)(2)(ii)" in citations
    # No duplicates
    assert len(citations) == len(set(citations))


def test_no_children_when_text_does_not_end_with_colon():
    hit = [SYNTHETIC_CHUNKS[1]]  # 29 CFR 1910.147(c)(1) (ends with ".")
    expanded = expand_context(hit, SYNTHETIC_CHUNKS, max_chunks=12)
    citations = [c["citation"] for c in expanded]

    assert citations[0] == "29 CFR 1910.147(c)(1)"
    assert "29 CFR 1910.147(c)" in citations
    assert "29 CFR 1910.147(c)(2)" in citations
    assert "29 CFR 1910.147(c)(3)" in citations
    # Children of sibling (c)(2) should NOT be added because (c)(2) was not a retrieved hit
    assert "29 CFR 1910.147(c)(2)(i)" not in citations
    assert "29 CFR 1910.147(c)(2)(ii)" not in citations


def test_respects_max_chunks_and_original_order():
    hits = [SYNTHETIC_CHUNKS[3], SYNTHETIC_CHUNKS[1]]
    expanded = expand_context(hits, SYNTHETIC_CHUNKS, max_chunks=3)
    citations = [c["citation"] for c in expanded]

    assert len(expanded) == 3
    assert citations[0] == "29 CFR 1910.147(c)(2)(i)"
    assert citations[1] == "29 CFR 1910.147(c)(1)"