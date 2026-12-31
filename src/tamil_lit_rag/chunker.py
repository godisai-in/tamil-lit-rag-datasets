"""Structure-aware chunker for Tamil literary texts.

Treats each verse (NOT fixed-size character windows) as the atomic retrieval unit.
Supports:
  - Section headers: '# Section', '## Section', '[Section]', or lines ending with ':'
  - Numbered single-line or multi-line verses: '1. ...', '1) ...', '[1] ...'
  - Unnumbered single-line verses (e.g. Aathichoodi aphorisms)
  - Blank-line separated stanzas / couplets (e.g. Thirukkural)
  - Optional inline commentary markers: 'பொருள்:', 'விளக்கம்:', 'Meaning:', 'Commentary:'
"""

import re
from typing import List, Tuple, Optional

from .normalizer import normalize_tamil_text, slugify_identifier
from .schema import VerseRecord

_SECTION_MD_RE = re.compile(r"^#{1,3}\s+(.+)$")
_SECTION_BRACKET_RE = re.compile(r"^\[([^\d\]]+)\]$")
_NUMBERED_VERSE_RE = re.compile(r"^(?:\[?(\d+)\]?[.)\-\s]+)(.+)$")
_COMMENTARY_RE = re.compile(
    r"^(?:பொருள்|விளக்கம்|உரை|meaning|commentary|explanation)\s*[:\-]\s*(.+)$",
    re.IGNORECASE,
)


def _split_inline_commentary(line: str) -> Tuple[str, Optional[str]]:
    """Split a single line if it contains an explicit commentary marker."""
    match = re.search(
        r"\s+(?:பொருள்|விளக்கம்|உரை|meaning|commentary|explanation)\s*[:\-]\s*(.+)$",
        line,
        re.IGNORECASE,
    )
    if match:
        verse_part = line[: match.start()].strip(" -|—–")
        commentary_part = match.group(1).strip()
        if verse_part:
            return verse_part, commentary_part or None
    return line, None


def _is_section_header(line: str) -> Optional[str]:
    """Return the section title if a line represents a literary section header."""
    m = _SECTION_MD_RE.match(line)
    if m:
        return m.group(1).strip()
    m = _SECTION_BRACKET_RE.match(line)
    if m:
        return m.group(1).strip()
    if line.endswith(":") and not _COMMENTARY_RE.match(line) and len(line) <= 80:
        return line[:-1].strip()
    return None


def chunk_literature(
    raw_text: str,
    work: str = "Aathichoodi",
    source: str = "user-input",
    licence: str = "Public Domain",
) -> List[VerseRecord]:
    """Parse raw Tamil literary text into structured VerseRecord objects."""
    cleaned = normalize_tamil_text(raw_text)
    if not cleaned:
        return []

    work_clean = normalize_tamil_text(work) or "Untitled Work"
    work_slug = slugify_identifier(work_clean)
    current_section = "general"
    records: List[VerseRecord] = []
    seen_ids: set = set()
    verse_counter = 0

    def add_record(
        text: str,
        explicit_num: Optional[int] = None,
        commentary: Optional[str] = None,
    ) -> None:
        nonlocal verse_counter
        verse_text = normalize_tamil_text(text)
        if not verse_text:
            return
        verse_counter = explicit_num if explicit_num is not None else verse_counter + 1
        sec_slug = slugify_identifier(current_section)
        rec_id = f"{work_slug}:{sec_slug}:{verse_counter}"
        # O(1) duplicate-ID check using maintained set instead of rebuilding a set every verse
        if rec_id in seen_ids:
            rec_id = f"{rec_id}-{len(records) + 1}"
        seen_ids.add(rec_id)
        records.append(
            VerseRecord(
                id=rec_id,
                work=work_clean,
                section=current_section,
                verse=verse_counter,
                text=verse_text,
                commentary=normalize_tamil_text(commentary) if commentary else None,
                source=source,
                licence=licence,
            )
        )

    lines = cleaned.split("\n")
    pending_text: List[str] = []
    pending_num: Optional[int] = None
    pending_commentary: List[str] = []
    in_commentary = False

    def flush_pending() -> None:
        nonlocal pending_text, pending_num, pending_commentary, in_commentary
        if pending_text:
            add_record(
                text="\n".join(pending_text),
                explicit_num=pending_num,
                commentary=" ".join(pending_commentary) if pending_commentary else None,
            )
        pending_text = []
        pending_num = None
        pending_commentary = []
        in_commentary = False

    for raw_line in lines:
        line = raw_line.strip()
        if not line:
            flush_pending()
            continue

        # 1. Section header?
        header = _is_section_header(line)
        if header:
            flush_pending()
            current_section = header
            continue

        # 2. Standalone commentary line attached to previous verse?
        comm_match = _COMMENTARY_RE.match(line)
        if comm_match:
            if pending_text:
                pending_commentary.append(comm_match.group(1).strip())
                in_commentary = True
            elif records:
                # Attach commentary to the most recently emitted verse
                prev = records[-1]
                prev_comm = prev.commentary or ""
                records[-1] = prev.model_copy(
                    update={
                        "commentary": (prev_comm + " " + comm_match.group(1).strip()).strip()
                    }
                )
            continue

        # 3. Numbered verse line?
        num_match = _NUMBERED_VERSE_RE.match(line)
        if num_match:
            flush_pending()
            pending_num = int(num_match.group(1))
            body, inline_comm = _split_inline_commentary(num_match.group(2).strip())
            pending_text.append(body)
            if inline_comm:
                pending_commentary.append(inline_comm)
                in_commentary = True
            continue

        # 4. Continuation commentary line
        if in_commentary:
            pending_commentary.append(line)
            continue

        # 5. Single-line aphorism with inline commentary (e.g., Aathichoodi)
        body, inline_comm = _split_inline_commentary(line)
        if inline_comm:
            flush_pending()
            add_record(text=body, commentary=inline_comm)
            continue

        # 6. Otherwise accumulate multi-line verse lines until a blank line / marker
        pending_text.append(body)

    flush_pending()
    return records
