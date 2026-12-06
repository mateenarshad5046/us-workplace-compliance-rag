import json
import re
import xml.etree.ElementTree as ET
from pathlib import Path
import httpx

RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")
OUTPUT_FILE = PROCESSED_DIR / "osha_chunks.jsonl"

ECFR_BASE = "https://www.ecfr.gov/api/versioner/v1"

# Target MVP standards: (part, section_or_none, label)
TARGETS = [
    ("1910", "1910.132", "29_CFR_1910_132_PPE"),
    ("1910", "1910.147", "29_CFR_1910_147_LOTO"),
    ("1910", "1910.178", "29_CFR_1910_178_Forklifts"),
    ("1904", None, "29_CFR_1904_Recordkeeping"),
]

ROMAN_RE = re.compile(r"^(i|ii|iii|iv|v|vi|vii|viii|ix|x|xi|xii)$")
PARA_PREFIX_RE = re.compile(r"^\(([a-zA-Z0-9]+)\)")


def clean_text(elem: ET.Element | None) -> str:
    if elem is None:
        return ""
    return " ".join("".join(elem.itertext()).split())


def get_title29_date(client: httpx.Client) -> str:
    resp = client.get(f"{ECFR_BASE}/titles.json", timeout=30.0)
    resp.raise_for_status()
    for title in resp.json().get("titles", []):
        if title.get("number") == 29:
            return title["up_to_date_as_of"]
    raise RuntimeError("Title 29 metadata not found in eCFR response.")


def fetch_raw_xml(client: httpx.Client, date: str, part: str, section: str | None, label: str) -> Path:
    url = f"{ECFR_BASE}/full/{date}/title-29.xml?part={part}"
    if section:
        url += f"&section={section}"

    resp = client.get(url, timeout=60.0)
    resp.raise_for_status()

    out_path = RAW_DIR / f"{label}.xml"
    out_path.write_text(resp.text, encoding="utf-8")
    return out_path

def update_hierarchy(
    stack: list[str], token: str, next_token: str | None = None
) -> list[str]:
    """
    Tracks standard CFR paragraph nesting:
    Level 0: (a)-(z) | Level 1: (1)-(99) | Level 2: (i)-(xx)
    Level 3: (A)-(Z) / (a)-(z) | Level 4: (1)-(99) | Level 5: (i)-(xx)
    """
    roman_order = (
        "i", "ii", "iii", "iv", "v", "vi", "vii", "viii", "ix", "x",
        "xi", "xii", "xiii", "xiv", "xv", "xvi", "xvii", "xviii", "xix", "xx",
    )

    # Reconstruct positional slots [lvl0, lvl1, lvl2, lvl3, lvl4, lvl5]
    slots = ["", "", "", "", "", ""]
    for idx, item in enumerate(stack):
        if item.isdigit():
            if not slots[1]:
                slots[1] = item
            else:
                slots[4] = item
        elif item.isupper():
            slots[3] = item
        elif idx == 0 and item.islower() and len(item) == 1:
            slots[0] = item
        elif not slots[2] and item in roman_order:
            slots[2] = item
        elif slots[2] and not slots[3] and item.islower() and len(item) == 1:
            slots[3] = item
        else:
            slots[5] = item

    if token.isdigit():
        if slots[3]:
            if not slots[4] and token == "1":
                level = 4
            elif slots[4] and token == str(int(slots[4]) + 1):
                level = 4
            else:
                level = 1
        else:
            level = 1
    elif token.isupper():
        level = 3
    elif token.islower():
        expected_lvl0 = (
            chr(ord(slots[0]) + 1)
            if (slots[0] and slots[0] < "z")
            else ("a" if not slots[0] else None)
        )
        if (
            slots[2]
            and slots[3]
            and slots[3].islower()
            and slots[3] < "z"
            and token == chr(ord(slots[3]) + 1)
            and next_token != "1"
        ):
            level = 3
        elif (
            slots[2]
            and slots[0]
            and not slots[3]
            and token == "a"
            and token != expected_lvl0
            and next_token != "1"
        ):
            level = 3
        elif token not in roman_order:
            level = 0
        elif len(token) > 1:
            level = 5 if slots[4] else 2
        else:
            # Ambiguous single-character token ('i', 'v', 'x')
            prev_letter = slots[0]
            prev_roman = slots[2]
            has_digit_or_roman = bool(slots[1] or slots[2])
            if prev_roman in roman_order:
                r_idx = roman_order.index(prev_roman)
                expected_roman = (
                    roman_order[r_idx + 1] if r_idx + 1 < len(roman_order) else None
                )
            elif slots[1]:
                expected_roman = "i"
            else:
                expected_roman = None

            next_is_sibling_digit = bool(
                next_token and next_token.isdigit() and next_token != "1"
            )

            if next_token == "1":
                level = 0
            elif len(stack) == 1 and prev_letter and token == expected_lvl0:
                level = 0
            elif slots[4]:
                level = 5
            elif (
                prev_letter
                and token == expected_lvl0
                and next_token != "ii"
                and not next_is_sibling_digit
            ):
                level = 0
            elif has_digit_or_roman and token == expected_roman:
                level = 2
            elif len(stack) >= 2 and prev_letter and token == expected_lvl0:
                level = 0
            elif has_digit_or_roman:
                level = 2
            else:
                level = 0
    else:
        level = 0

    slots[level] = token
    for deeper in range(level + 1, 6):
        slots[deeper] = ""

    return [t for t in slots if t]


def parse_xml_to_chunks(xml_path: Path, part: str, date: str) -> list[dict]:
    tree = ET.parse(xml_path)
    root = tree.getroot()
    chunks: list[dict] = []

    token_pat = r"[a-zA-Z]|[1-9]\d?|x{0,2}(?:i{1,3}|iv|vi{0,3}|ix|x)"
    single_label_re = re.compile(rf"\(({token_pat})\)")
    inline_label_re = re.compile(
        rf"(?:^|(?:[.!?:;][\"'”’]?\s+)|(?:[—–]\s*))"
        rf"((?:\((?:{token_pat})\))+)"
        rf"(?=\s|$)"
    )

    for div in root.iter("DIV8"):
        if div.attrib.get("TYPE") != "SECTION":
            continue

        sec_num = div.attrib.get("N", "").strip()
        sec_title = clean_text(div.find("HEAD")) or f"29 CFR {sec_num}"

        appendix_paragraphs = {
            p
            for tag in ("DIV9", "APPENDIX", "EXTRACT")
            for block in div.findall(f".//{tag}")
            for p in block.findall(".//P")
        }
        note_paragraphs = {
            p
            for tag in ("NOTE", "FTNT")
            for block in div.findall(f".//{tag}")
            for p in block.findall(".//P")
        }

        para_stack: list[str] = []
        continuation_index = 0
        seen_citations: set[str] = set()
        paragraphs = [p for p in div.findall(".//P") if p not in appendix_paragraphs]

        if not paragraphs:
            body_text = clean_text(div)
            if body_text:
                chunks.append({
                    "citation": f"29 CFR {sec_num}",
                    "part": part,
                    "section": sec_num,
                    "section_title": sec_title,
                    "effective_date": date,
                    "source_url": f"https://www.ecfr.gov/current/title-29/section-{sec_num}",
                    "text": f"[{sec_title}] {body_text}",
                })
            continue

        # Pre-extract labeled segments per paragraph so update_hierarchy can look ahead 1 token
        parsed_paragraphs: list[tuple[str, list[re.Match[str]]]] = []
        all_tokens: list[str] = []
        for p in paragraphs:
            text = clean_text(p)
            if not text:
                continue
            if p in note_paragraphs:
                parsed_paragraphs.append((text, []))
            else:
                matches = list(inline_label_re.finditer(text))
                parsed_paragraphs.append((text, matches))
                for m in matches:
                    all_tokens.extend(single_label_re.findall(m.group(1)))

        token_cursor = 0

        for text, matches in parsed_paragraphs:
            if not matches:
                continuation_index += 1
                suffix = "".join(f"({t})" for t in para_stack)
                citation = f"29 CFR {sec_num}{suffix}"
                chunks.append({
                    "citation": citation,
                    "part": part,
                    "section": sec_num,
                    "section_title": sec_title,
                    "effective_date": date,
                    "source_url": f"https://www.ecfr.gov/current/title-29/section-{sec_num}",
                    "text": f"[{citation} — {sec_title}] {text}",
                    "is_continuation": True,
                    "continuation_index": continuation_index,
                })
                continue

            # Filter out mid-paragraph matches that would collide with an already-seen citation
            valid_matches: list[tuple[re.Match[str], list[str], list[str | None]]] = []
            sim_stack = list(para_stack)
            sim_seen = set(seen_citations)
            local_cursor = token_cursor
            for m in matches:
                toks = single_label_re.findall(m.group(1))
                next_toks = [
                    all_tokens[local_cursor + k + 1]
                    if local_cursor + k + 1 < len(all_tokens)
                    else None
                    for k in range(len(toks))
                ]
                local_cursor += len(toks)
                cand_stack = list(sim_stack)
                for tok, n_tok in zip(toks, next_toks):
                    cand_stack = update_hierarchy(cand_stack, tok, n_tok)
                cand_citation = f"29 CFR {sec_num}" + "".join(f"({t})" for t in cand_stack)
                if m.start(1) > 0 and cand_citation in sim_seen:
                    continue
                sim_stack = cand_stack
                sim_seen.add(cand_citation)
                valid_matches.append((m, toks, next_toks))

            token_cursor = local_cursor

            if not valid_matches:
                continuation_index += 1
                suffix = "".join(f"({t})" for t in para_stack)
                citation = f"29 CFR {sec_num}{suffix}"
                chunks.append({
                    "citation": citation,
                    "part": part,
                    "section": sec_num,
                    "section_title": sec_title,
                    "effective_date": date,
                    "source_url": f"https://www.ecfr.gov/current/title-29/section-{sec_num}",
                    "text": f"[{citation} — {sec_title}] {text}",
                    "is_continuation": True,
                    "continuation_index": continuation_index,
                })
                continue

            # Emit any unlabeled leading text before the first valid inline label
            first_match = valid_matches[0][0]
            if first_match.start(1) > 0:
                lead_text = text[: first_match.start(1)].strip()
                if lead_text:
                    continuation_index += 1
                    suffix = "".join(f"({t})" for t in para_stack)
                    citation = f"29 CFR {sec_num}{suffix}"
                    chunks.append({
                        "citation": citation,
                        "part": part,
                        "section": sec_num,
                        "section_title": sec_title,
                        "effective_date": date,
                        "source_url": f"https://www.ecfr.gov/current/title-29/section-{sec_num}",
                        "text": f"[{citation} — {sec_title}] {lead_text}",
                        "is_continuation": True,
                        "continuation_index": continuation_index,
                    })

            for i, (match, toks, next_toks) in enumerate(valid_matches):
                start = match.start(1)
                end = (
                    valid_matches[i + 1][0].start(1)
                    if i + 1 < len(valid_matches)
                    else len(text)
                )
                seg_text = text[start:end].strip()
                if not seg_text:
                    continue

                for tok, n_tok in zip(toks, next_toks):
                    para_stack = update_hierarchy(para_stack, tok, n_tok)

                continuation_index = 0
                suffix = "".join(f"({t})" for t in para_stack)
                citation = f"29 CFR {sec_num}{suffix}"
                seen_citations.add(citation)

                chunks.append({
                    "citation": citation,
                    "part": part,
                    "section": sec_num,
                    "section_title": sec_title,
                    "effective_date": date,
                    "source_url": f"https://www.ecfr.gov/current/title-29/section-{sec_num}",
                    "text": f"[{citation} — {sec_title}] {seg_text}",
                })

    return chunks




def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    all_chunks: list[dict] = []

    with httpx.Client(headers={"User-Agent": "SafetyGuard-OSHA-RAG/0.1"}) as client:
        rev_date = get_title29_date(client)
        print(f"Fetched Title 29 revision date: {rev_date}")

        for part, section, label in TARGETS:
            print(f"Downloading {label}...")
            xml_path = fetch_raw_xml(client, rev_date, part, section, label)
            chunks = parse_xml_to_chunks(xml_path, part, rev_date)
            all_chunks.extend(chunks)
            print(f"  -> Extracted {len(chunks)} citation-tagged chunks")

    with OUTPUT_FILE.open("w", encoding="utf-8") as f:
        for idx, chunk in enumerate(all_chunks):
            record = {"chunk_id": f"osha_{idx:05d}", **chunk}
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"\nDone. Wrote {len(all_chunks)} total chunks to {OUTPUT_FILE}")


if __name__ == "__main__":
    main()