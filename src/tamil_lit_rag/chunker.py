"""Structure-aware chunker for Tamil literary texts.

Splits Tamil literature strictly along section and verse boundaries (never
fixed-size character or token windows) and emits validated VerseRecord objects.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Literal

from tamil_lit_rag.normalize import normalize_line, normalize_tamil
from tamil_lit_rag.schema import VerseRecord, save_records_jsonl

ChunkMode = Literal["auto", "single_line", "stanza", "fixed_lines"]

# Heading patterns:
# - Markdown headings: #, ##, ###
# - Wikisource headings: == Title ==, === Subtitle ===
# - Bracketed section labels: [உயிர் வருக்கம்]
# - Explicit Tamil structural headers: அதிகாரம் ..., பால் ..., இயல் ..., ... வருக்கம்:
_MD_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*#*$")
_WIKI_HEADING_RE = re.compile(r"^(={2,6})\s*(.+?)\s*\1$")
_BRACKET_HEADING_RE = re.compile(r"^\[(.+?)\]$")
_COLON_HEADING_RE = re.compile(
    r"^((?:உயிர்|உயிர்மெய்|மெய்|ஆய்த|ககர|சகர|தகர|நகர|பகர|மகர|வகர)?\s*"
    r"(?:வருக்கம்|பால்|இயல்|அதிகாரம்|பகுதி|படலம்|காண்டம்|பாயிரம்|கடவுள் வாழ்த்து).*):$"
)
_TAMIL_STRUCTURAL_PREFIX_RE = re.compile(
    r"^(?:பால்|இயல்|அதிகாரம்|பகுதி|படலம்|காண்டம்)\s*(?:[-:–—]|\d+)?\s*.+$"
)

# Optional leading verse number prefixes: "1. ", "1) ", "1 - ", "குறள் 1: ", "பாடல் 1."
_VERSE_NUM_PREFIX_RE = re.compile(
    r"^(?:(?:குறள்|பாடல்|செய்யுள்|verse)\s*)?(\d+)\s*(?:[.):–—-])\s*(.*)$",
    re.IGNORECASE,
)

# Inline commentary line markers
_COMMENTARY_PREFIX_RE = re.compile(
    r"^(?:உரை|பொருள்|விளக்கம்|தெளிவுரை|commentary|meaning)\s*[:–—-]\s*(.+)$",
    re.IGNORECASE,
)


def _parse_heading(line: str) -> tuple[int, str] | None:
    """Return (level, heading_title) if *line* is a section heading, else None."""
    md = _MD_HEADING_RE.match(line)
    if md:
        return len(md.group(1)), normalize_line(md.group(2))

    wiki = _WIKI_HEADING_RE.match(line)
    if wiki:
        # == Title == -> level 1, === Subtitle === -> level 2
        return max(1, len(wiki.group(1)) - 1), normalize_line(wiki.group(2))

    bracket = _BRACKET_HEADING_RE.match(line)
    if bracket:
        return 1, normalize_line(bracket.group(1))

    colon = _COLON_HEADING_RE.match(line)
    if colon:
        return 1, normalize_line(colon.group(1))

    if _TAMIL_STRUCTURAL_PREFIX_RE.match(line):
        # Assign natural hierarchy levels for classical Tamil divisions
        if line.startswith("பால்"):
            return 1, line
        if line.startswith("இயல்"):
            return 2, line
        if line.startswith("அதிகாரம்"):
            return 3, line
        return 1, line

    return None


def _update_section_stack(stack: list[tuple[int, str]], level: int, title: str) -> None:
    while stack and stack[-1][0] >= level:
        stack.pop()
    stack.append((level, title))


def _format_section(stack: list[tuple[int, str]], default_section: str | None) -> str | None:
    if not stack:
        return default_section
    return " / ".join(title for _, title in stack)


def _strip_verse_number(line: str) -> tuple[int | None, str]:
    match = _VERSE_NUM_PREFIX_RE.match(line)
    if not match:
        return None, line
    return int(match.group(1)), match.group(2).strip()


def _detect_mode(normalized_text: str) -> Literal["single_line", "stanza"]:
    """Infer whether blank-line blocks represent multi-line stanzas or 1-line verses."""
    blocks = [b for b in normalized_text.split("\n\n") if b.strip()]
    multi_line_blocks = 0
    single_line_blocks = 0

    for block in blocks:
        content_lines = [
            ln for ln in block.split("\n")
            if ln.strip() and _parse_heading(ln.strip()) is None
            and _COMMENTARY_PREFIX_RE.match(ln.strip()) is None
        ]
        if not content_lines:
            continue
        if len(content_lines) >= 2:
            multi_line_blocks += 1
        else:
            single_line_blocks += 1

    # If there are multiple blank-line-separated blocks and most have 2+ lines
    # (e.g. couplets or quatrains), treat each block as a stanza.
    if multi_line_blocks >= 2 and multi_line_blocks >= single_line_blocks:
        return "stanza"

    # If a single large block has many lines (e.g. a whole section of Aathichoodi
    # verses listed one per line), treat each line as a verse.
    return "single_line"


def _emit_record(
    *,
    verse_lines: list[str],
    commentary_lines: list[str],
    explicit_number: int | None,
    auto_counter: int,
    work: str,
    section: str | None,
    source: str,
    licence: str,
) -> tuple[VerseRecord, int]:
    verse_num = explicit_number if explicit_number is not None else auto_counter
    next_counter = verse_num + 1
    commentary = " ".join(commentary_lines).strip() if commentary_lines else None
    record = VerseRecord(
        work=work,
        section=section,
        verse=verse_num,
        lines=verse_lines,
        text="\n".join(verse_lines),
        commentary=commentary,
        source=source,
        licence=licence,
    )
    return record, next_counter


def chunk_text(
    raw_text: str,
    *,
    work: str,
    source: str,
    licence: str,
    mode: ChunkMode = "auto",
    lines_per_verse: int | None = None,
    default_section: str | None = None,
) -> list[VerseRecord]:
    """Normalise and split Tamil literary text along section and verse boundaries.

    Args:
        raw_text: Raw Tamil text (plain text, Markdown, or Wikisource-style headings).
        work: Name of the literary work (e.g. ``"Aathichoodi"``).
        source: Source URL or citation for provenance.
        licence: Reuse licence string.
        mode: One of ``"auto"``, ``"single_line"``, ``"stanza"``, or ``"fixed_lines"``.
        lines_per_verse: Required when ``mode="fixed_lines"`` (e.g. 2 for couplets, 4 for quatrains).
        default_section: Fallback section name before any heading is encountered.

    Returns:
        Ordered list of validated ``VerseRecord`` objects.
    """
    normalized = normalize_tamil(raw_text, preserve_blank_lines=True)
    if not normalized:
        return []

    resolved_mode: Literal["single_line", "stanza", "fixed_lines"]
    if mode == "auto":
        resolved_mode = _detect_mode(normalized)
    else:
        resolved_mode = mode

    if resolved_mode == "fixed_lines":
        if lines_per_verse is None or lines_per_verse < 1:
            raise ValueError("lines_per_verse >= 1 is required when mode='fixed_lines'")

    records: list[VerseRecord] = []
    section_stack: list[tuple[int, str]] = []
    verse_counter = 1

    buf_lines: list[str] = []
    buf_commentary: list[str] = []
    buf_explicit_num: int | None = None

    def flush() -> None:
        nonlocal buf_lines, buf_commentary, buf_explicit_num, verse_counter
        if not buf_lines:
            buf_commentary = []
            buf_explicit_num = None
            return
        record, verse_counter = _emit_record(
            verse_lines=buf_lines,
            commentary_lines=buf_commentary,
            explicit_number=buf_explicit_num,
            auto_counter=verse_counter,
            work=work,
            section=_format_section(section_stack, default_section),
            source=source,
            licence=licence,
        )
        records.append(record)
        buf_lines = []
        buf_commentary = []
        buf_explicit_num = None

    for raw_line in normalized.split("\n"):
        line = raw_line.strip()

        # Blank line: flushes stanza/fixed-line buffer
        if not line:
            if resolved_mode in ("stanza", "fixed_lines"):
                flush()
            continue

        # Section heading: never cross section boundaries
        heading = _parse_heading(line)
        if heading is not None:
            flush()
            level, title = heading
            _update_section_stack(section_stack, level, title)
            continue

        # Inline commentary line attaches to current buffered verse (or last emitted single-line verse)
        commentary_match = _COMMENTARY_PREFIX_RE.match(line)
        if commentary_match:
            commentary_text = commentary_match.group(1).strip()
            if buf_lines:
                buf_commentary.append(commentary_text)
            elif records:
                prev = records[-1]
                combined = (
                    f"{prev.commentary} {commentary_text}".strip()
                    if prev.commentary
                    else commentary_text
                )
                records[-1] = prev.model_copy(update={"commentary": combined})
            continue

        explicit_num, body = _strip_verse_number(line)

        if resolved_mode == "single_line":
            if not body:
                continue
            buf_lines = [body]
            buf_explicit_num = explicit_num
            flush()
            continue

        if resolved_mode == "stanza":
            # A numbered prefix mid-block indicates a new verse even without a blank line
            if explicit_num is not None and buf_lines:
                flush()
            if explicit_num is not None and buf_explicit_num is None:
                buf_explicit_num = explicit_num
            if body:
                buf_lines.append(body)
            continue

        # resolved_mode == "fixed_lines"
        if explicit_num is not None and buf_lines:
            flush()
        if explicit_num is not None and buf_explicit_num is None:
            buf_explicit_num = explicit_num
        if body:
            buf_lines.append(body)
            if lines_per_verse is not None and len(buf_lines) == lines_per_verse:
                flush()

    flush()
    return records


def load_source_registry(sources_path: str | Path = "data/sources.json") -> dict[str, dict]:
    """Load the works registry keyed by work ``id`` (e.g. 'aathichoodi')."""
    payload = json.loads(Path(sources_path).read_text(encoding="utf-8"))
    return {entry["id"]: entry for entry in payload.get("works", [])}


def chunk_work_file(
    raw_path: str | Path,
    *,
    work_id: str,
    sources_path: str | Path = "data/sources.json",
    mode: ChunkMode = "auto",
) -> list[VerseRecord]:
    """Chunk a raw text file using metadata from ``data/sources.json``."""
    registry = load_source_registry(sources_path)
    if work_id not in registry:
        known = ", ".join(sorted(registry))
        raise KeyError(f"Unknown work_id '{work_id}'. Known works: {known}")

    meta = registry[work_id]
    raw_text = Path(raw_path).read_text(encoding="utf-8")
    lines_per_verse = meta.get("lines_per_verse")

    return chunk_text(
        raw_text,
        work=meta["work"],
        source=meta["source_url"],
        licence=meta["licence"],
        mode=mode,
        lines_per_verse=lines_per_verse,
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Split a Tamil literary text file into structure-aware VerseRecord JSONL."
    )
    parser.add_argument("--input", required=True, help="Path to raw UTF-8 Tamil text file.")
    parser.add_argument("--output", required=True, help="Destination JSONL file path.")
    parser.add_argument("--work-id", help="Work ID from data/sources.json (e.g. aathichoodi).")
    parser.add_argument("--sources", default="data/sources.json", help="Path to sources.json.")
    parser.add_argument("--work", help="Work name (used when --work-id is not provided).")
    parser.add_argument("--source", help="Source URL/citation (when --work-id is not provided).")
    parser.add_argument("--licence", help="Reuse licence (when --work-id is not provided).")
    parser.add_argument(
        "--mode",
        choices=("auto", "single_line", "stanza", "fixed_lines"),
        default="auto",
        help="Verse boundary detection strategy.",
    )
    parser.add_argument("--lines-per-verse", type=int, default=None)

    args = parser.parse_args(argv)

    if args.work_id:
        records = chunk_work_file(
            args.input,
            work_id=args.work_id,
            sources_path=args.sources,
            mode=args.mode,
        )
    else:
        if not (args.work and args.source and args.licence):
            parser.error("Either --work-id or all of --work, --source, and --licence are required.")
        raw_text = Path(args.input).read_text(encoding="utf-8")
        records = chunk_text(
            raw_text,
            work=args.work,
            source=args.source,
            licence=args.licence,
            mode=args.mode,
            lines_per_verse=args.lines_per_verse,
        )

    count = save_records_jsonl(records, args.output)
    print(f"Wrote {count} verse record(s) to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
