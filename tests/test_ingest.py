import re
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from ingest import parse_xml_to_chunks, update_hierarchy

FIXTURE_1910 = """<?xml version="1.0"?>
<DIV5 N="1910" TYPE="PART">
  <DIV8 N="1910.132" TYPE="SECTION">
    <HEAD>§ 1910.132 General requirements.</HEAD>
    <P>(d) <I>Hazard assessment and equipment selection.</I> (1) The employer shall assess the workplace.</P>
    <P>(i) Select, and have each affected employee use, the types of PPE.</P>
    <P>(h) <I>Payment for protective equipment.</I> (1) Protective equipment shall be provided at no cost.</P>
    <P>(i) <I>Employee-owned PPE.</I> Where employees provide their own protective equipment.</P>
  </DIV8>
  <DIV8 N="1910.147" TYPE="SECTION">
    <HEAD>§ 1910.147 The control of hazardous energy (lockout/tagout).</HEAD>
    <P>(c) <I>General</I>—(4) <I>Energy control procedure.</I> (i) Procedures shall be developed, documented and utilized.</P>
    <P>(ii) The procedures shall clearly and specifically outline the scope:</P>
    <P>(A) A specific statement of the intended use of the procedure;</P>
  </DIV8>
</DIV5>
"""


def run_tests() -> None:
    # 1. Direct hierarchy unit checks for "(i)" resolution
    assert update_hierarchy(["h"], "i") == ["i"], "Expected (h) -> (i) at depth 1 to be letter"
    assert update_hierarchy(["d", "1"], "i") == ["d", "1", "i"], "Expected (d)(1) -> (i) to be roman"
    assert update_hierarchy(["c", "4"], "i") == ["c", "4", "i"], "Expected (c)(4) -> (i) to be roman"

    all_chunks: list[dict] = []

    # 2. Parse attached 29_CFR_1904_Recordkeeping.xml (from data/raw or current dir)
    rec_paths = [
        Path("data/raw/29_CFR_1904_Recordkeeping.xml"),
        Path("29_CFR_1904_Recordkeeping.xml"),
    ]
    rec_xml = next((p for p in rec_paths if p.exists()), None)
    assert rec_xml is not None, "29_CFR_1904_Recordkeeping.xml not found"
    all_chunks.extend(parse_xml_to_chunks(rec_xml, "1904", "2026-01-01"))

    # 3. Parse 1910 XMLs from data/raw if present, otherwise use inline 1910 fixture
    raw_1910 = [
        Path("data/raw/29_CFR_1910_132_PPE.xml"),
        Path("data/raw/29_CFR_1910_147_LOTO.xml"),
        Path("data/raw/29_CFR_1910_178_Forklifts.xml"),
    ]
    if all(p.exists() for p in raw_1910):
        for p in raw_1910:
            all_chunks.extend(parse_xml_to_chunks(p, "1910", "2026-01-01"))
    else:
        with tempfile.NamedTemporaryFile("w", suffix=".xml", delete=False, encoding="utf-8") as tmp:
            tmp.write(FIXTURE_1910)
            tmp_path = Path(tmp.name)
        try:
            all_chunks.extend(parse_xml_to_chunks(tmp_path, "1910", "2026-01-01"))
        finally:
            tmp_path.unlink(missing_ok=True)

    citations = {c["citation"] for c in all_chunks}

    # Assert required nested citations exist
    for expected in (
        "29 CFR 1904.39(a)(1)",
        "29 CFR 1910.147(c)(4)(i)",
        "29 CFR 1910.147(c)(4)(ii)(A)",
    ):
        assert expected in citations, f"Missing expected citation: {expected}"

    # Assert no citation jumps straight from section to a roman numeral
    # (1910.132 ends at (h), so 1910.132(i) would be an invalid roman jump; also check multi-char romans like (ii)-(xii))
    assert "29 CFR 1910.132(i)" not in citations, "Invalid jump to 29 CFR 1910.132(i)"
    bad_roman_jump_re = re.compile(r"^29 CFR \d+\.\d+\((?:ii|iii|iv|vi|vii|viii|ix|xi|xii)\)")
    for c in all_chunks:
        assert not bad_roman_jump_re.match(c["citation"]), f"Invalid roman jump: {c['citation']}"

    # Assert all non-continuation citations are unique
    non_cont = [c["citation"] for c in all_chunks if not c.get("is_continuation")]
    assert len(non_cont) == len(set(non_cont)), (
        f"Duplicate non-continuation citations found: {len(non_cont)} vs {len(set(non_cont))}"
    )

    # Assert continuation fields are properly attached to unlabeled paragraphs
    cont_chunks = [c for c in all_chunks if c.get("is_continuation")]
    assert cont_chunks, "Expected continuation chunks for unlabeled paragraphs"
    assert all(
        c["is_continuation"] is True and isinstance(c["continuation_index"], int) and c["continuation_index"] >= 1
        for c in cont_chunks
    )

    print(f"All assertions passed. Total chunk count: {len(all_chunks)}")


if __name__ == "__main__":
    run_tests()