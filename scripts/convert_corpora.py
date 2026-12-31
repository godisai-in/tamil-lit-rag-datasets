"""Convert downloaded full public-domain Tamil literature files into data/raw/*_full.txt.

Place any of these downloaded files inside data/external/ and run:
    python scripts/convert_corpora.py

Supported input files in data/external/:
  - thirukkural.json (+ optional detail.json) -> data/raw/thirukkural_full.txt (1,330 couplets)
  - aathicudi.json                             -> data/raw/aathichoodi_full.txt (109 lines)
  - pmuni0016.html                             -> data/raw/naladiyar_full.txt   (400 venba stanzas)
"""

import html
import json
import re
import unicodedata
from pathlib import Path
from typing import Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[1]
EXTERNAL_DIR = PROJECT_ROOT / "data" / "external"
RAW_DIR = PROJECT_ROOT / "data" / "raw"


def _nfc(text: str) -> str:
    return unicodedata.normalize("NFC", " ".join(text.split()))


def convert_thirukkural() -> Optional[int]:
    kural_path = EXTERNAL_DIR / "thirukkural.json"
    if not kural_path.exists():
        print("[SKIP] data/external/thirukkural.json not found.")
        return None

    data = json.loads(kural_path.read_text(encoding="utf-8-sig"))
    chapter_map: Dict[int, str] = {}

    detail_path = EXTERNAL_DIR / "detail.json"
    if detail_path.exists():
        detail = json.loads(detail_path.read_text(encoding="utf-8-sig"))
        for paul in detail:
            for group in paul.get("section", {}).get("detail", []):
                for cg in group.get("chapterGroup", {}).get("detail", []):
                    for chap in cg.get("chapters", {}).get("detail", []):
                        name = chap.get("name", "")
                        start, end = chap.get("start"), chap.get("end")
                        if name and isinstance(start, int) and isinstance(end, int):
                            label = f"{name} ({chap.get('translation', '')})".strip(" ()")
                            for n in range(start, end + 1):
                                chapter_map[n] = label
                for chap in group.get("chapters", {}).get("detail", []):
                    name = chap.get("name", "")
                    start, end = chap.get("start"), chap.get("end")
                    if name and isinstance(start, int) and isinstance(end, int):
                        label = f"{name} ({chap.get('translation', '')})".strip(" ()")
                        for n in range(start, end + 1):
                            chapter_map[n] = label

    kurals = data.get("kural", data if isinstance(data, list) else [])
    lines: List[str] = []
    last_section: Optional[str] = None
    count = 0

    for item in kurals:
        num = int(item.get("Number", count + 1))
        section = chapter_map.get(num, f"அதிகாரம் {((num - 1) // 10) + 1}")
        if section != last_section:
            if lines:
                lines.append("")
            lines.append(f"# {_nfc(section)}")
            last_section = section

        line1 = _nfc(str(item.get("Line1", "")))
        line2 = _nfc(str(item.get("Line2", "")))
        meaning = _nfc(str(item.get("mv") or item.get("mk") or item.get("explanation") or ""))
        if not line1:
            continue
        lines.append(f"{num}. {line1}")
        if line2:
            lines.append(line2)
        if meaning:
            lines.append(f"பொருள்: {meaning}")
        lines.append("")
        count += 1

    out_path = RAW_DIR / "thirukkural_full.txt"
    out_path.write_text("\n".join(lines).strip() + "\n", encoding="utf-8")
    print(f"[OK] Thirukkural: wrote {count} couplets -> {out_path.relative_to(PROJECT_ROOT)}")
    return count


def convert_aathichoodi() -> Optional[int]:
    src_path = EXTERNAL_DIR / "aathicudi.json"
    if not src_path.exists():
        print("[SKIP] data/external/aathicudi.json not found.")
        return None

    data = json.loads(src_path.read_text(encoding="utf-8-sig"))
    items = (
        data.get("athisudi")
        or data.get("athichudi")
        or (data if isinstance(data, list) else [])
    )

    lines: List[str] = ["# ஆத்திச்சூடி (Aathichoodi)"]
    count = 0
    for idx, item in enumerate(items, start=1):
        if isinstance(item, str):
            text, meaning, num = _nfc(item), "", idx
        elif isinstance(item, dict):
            num = int(item.get("number") or item.get("Number") or idx)
            text = _nfc(
                str(
                    item.get("poem")
                    or item.get("line")
                    or item.get("athichudi")
                    or item.get("text")
                    or item.get("tamil")
                    or ""
                )
            )
            meaning = _nfc(
                str(
                    item.get("paraphrase")
                    or item.get("meaning")
                    or item.get("explanation")
                    or item.get("translation")
                    or ""
                )
            )
        else:
            continue

        if not text:
            continue
        lines.append(f"{num}. {text}")
        if meaning:
            lines.append(f"பொருள்: {meaning}")
        lines.append("")
        count += 1

    out_path = RAW_DIR / "aathichoodi_full.txt"
    out_path.write_text("\n".join(lines).strip() + "\n", encoding="utf-8")
    print(f"[OK] Aathichoodi: wrote {count} lines -> {out_path.relative_to(PROJECT_ROOT)}")
    return count


def convert_naladiyar() -> Optional[int]:
    src_path = EXTERNAL_DIR / "pmuni0016.html"
    if not src_path.exists():
        print("[SKIP] data/external/pmuni0016.html not found.")
        return None

    raw_html = src_path.read_text(encoding="utf-8-sig", errors="replace")
    text = re.sub(r"<br\s*/?>", "\n", raw_html, flags=re.IGNORECASE)
    text = re.sub(r"</p\s*>", "\n\n", text, flags=re.IGNORECASE)
    text = re.sub(r"<script.*?</script>", "", text, flags=re.IGNORECASE | re.DOTALL)
    text = re.sub(r"<style.*?</style>", "", text, flags=re.IGNORECASE | re.DOTALL)
    text = re.sub(r"<[^>]+>", "", text)
    text = html.unescape(text)
    text = unicodedata.normalize("NFC", text).replace("\r\n", "\n").replace("\r", "\n")

    verse_start_re = re.compile(r"^\s*(\d{1,3})\s*[.)]\s*(.*)$")
    raw_lines = [ln.strip() for ln in text.split("\n")]

    verses: List[tuple] = []
    current_num: Optional[int] = None
    current_buf: List[str] = []
    current_section = "நாலடியார் (Naladiyar)"

    def flush() -> None:
        nonlocal current_num, current_buf
        if current_num is not None and 1 <= current_num <= 400 and current_buf:
            tamil_lines = [ln for ln in current_buf if re.search(r"[\u0B80-\u0BFF]", ln)]
            if len(tamil_lines) >= 2:
                verses.append((current_section, current_num, tamil_lines[:6]))
        current_num = None
        current_buf = []

    for ln in raw_lines:
        if not ln:
            if current_num is not None and len(current_buf) >= 3:
                flush()
            continue

        m = verse_start_re.match(ln)
        if m:
            num = int(m.group(1))
            rest = m.group(2).strip()
            if num <= 40 and rest and len(rest.split()) <= 3 and current_num is not None and num < current_num:
                flush()
                current_section = rest
                continue
            if 1 <= num <= 400:
                if current_num is None or num == current_num + 1 or (num > current_num and num - current_num <= 5):
                    flush()
                    current_num = num
                    if rest:
                        current_buf.append(rest)
                    continue

        if current_num is not None and re.search(r"[\u0B80-\u0BFF]", ln):
            current_buf.append(ln)
            if len(current_buf) == 4:
                flush()

    flush()

    out_lines: List[str] = []
    last_sec: Optional[str] = None
    for sec, num, v_lines in verses:
        if sec != last_sec:
            if out_lines:
                out_lines.append("")
            out_lines.append(f"# {sec}")
            last_sec = sec
        out_lines.append(f"{num}. {v_lines[0]}")
        for cont in v_lines[1:]:
            out_lines.append(cont)
        out_lines.append("")

    out_path = RAW_DIR / "naladiyar_full.txt"
    out_path.write_text("\n".join(out_lines).strip() + "\n", encoding="utf-8")
    print(f"[OK] Naladiyar: wrote {len(verses)} venba stanzas -> {out_path.relative_to(PROJECT_ROOT)}")
    return len(verses)


def main() -> None:
    EXTERNAL_DIR.mkdir(parents=True, exist_ok=True)
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    results = {
        "Thirukkural": convert_thirukkural(),
        "Aathichoodi": convert_aathichoodi(),
        "Naladiyar": convert_naladiyar(),
    }
    found = {k: v for k, v in results.items() if v is not None}
    if not found:
        print(f"\nNo source files found yet in {EXTERNAL_DIR}. Place downloaded files there and rerun.")
    else:
        print(f"\nDone! Converted {sum(found.values())} total verses across {len(found)} work(s).")


if __name__ == "__main__":
    main()
