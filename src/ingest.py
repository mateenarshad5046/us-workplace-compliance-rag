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


def update_hierarchy(stack: list[str], token: str) -> list[str]:
    """
    Tracks standard CFR paragraph nesting:
    Level 0: (a)-(z) | Level 1: (1)-(99) | Level 2: (i)-(xii) | Level 3: (A)-(Z)
    """
    if token.isdigit():
        level = 1
    elif token.isupper():
        level = 3
    elif len(stack) >= 2 and ROMAN_RE.match(token):
        level = 2
    else:
        level = 0

    new_stack = stack[:level]
    while len(new_stack) < level:
        new_stack.append("")
    new_stack.append(token)
    return [t for t in new_stack if t]


def parse_xml_to_chunks(xml_path: Path, part: str, date: str) -> list[dict]:
    tree = ET.parse(xml_path)
    root = tree.getroot()
    chunks: list[dict] = []

    for div in root.iter("DIV8"):
        if div.attrib.get("TYPE") != "SECTION":
            continue

        sec_num = div.attrib.get("N", "").strip()
        sec_title = clean_text(div.find("HEAD")) or f"29 CFR {sec_num}"

        para_stack: list[str] = []
        paragraphs = div.findall(".//P")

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

        for p in paragraphs:
            text = clean_text(p)
            if not text:
                continue

            match = PARA_PREFIX_RE.match(text)
            if match:
                para_stack = update_hierarchy(para_stack, match.group(1))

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