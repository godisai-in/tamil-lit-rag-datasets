"""Lossless Unicode (NFC) normalisation and cleaning for Tamil literary texts."""

from __future__ import annotations

import re
import sys
import unicodedata
from pathlib import Path

# Invisible formatting noise commonly introduced by web copy-paste, PDFs, or OCR.
# Note: ZWJ (U+200D) and ZWNJ (U+200C) are intentionally preserved so valid Indic
# rendering sequences such as ஸ்ரீ are never altered.
_INVISIBLE_NOISE_RE = re.compile(
    "["
    "\ufeff"  # Byte Order Mark (BOM)
    "\u00ad"  # Soft hyphen
    "\u200b"  # Zero-width space
    "\u200e"  # Left-to-right mark
    "\u200f"  # Right-to-left mark
    "\u2060"  # Word joiner
    "]"
)

# Unicode horizontal whitespace characters (NBSP, thin/hair/ideographic spaces, tabs)
# excluding newline characters so verse line boundaries remain intact.
_HORIZONTAL_SPACE_RE = re.compile(
    r"[\t\u00a0\u1680\u2000-\u200a\u202f\u205f\u3000]+"
)
_MULTI_SPACE_RE = re.compile(r" {2,}")
_EXCESS_BLANK_LINES_RE = re.compile(r"\n{3,}")


def is_nfc(text: str) -> bool:
    """Return True if *text* is already in Unicode Normalization Form C (NFC)."""
    return unicodedata.is_normalized("NFC", text)


def normalize_line(line: str) -> str:
    """Normalise a single line of Tamil text to NFC without changing its wording."""
    if not line:
        return ""
    cleaned = _INVISIBLE_NOISE_RE.sub("", line)
    cleaned = unicodedata.normalize("NFC", cleaned)
    cleaned = _HORIZONTAL_SPACE_RE.sub(" ", cleaned)
    cleaned = _MULTI_SPACE_RE.sub(" ", cleaned)
    return cleaned.strip()


def normalize_tamil(text: str, *, preserve_blank_lines: bool = True) -> str:
    """Normalise Tamil literary text to Unicode NFC and clean layout noise.

    Guarantees:
    - Applies canonical Unicode NFC composition (e.g. decomposed Tamil vowel signs
      such as கொ, கோ, கௌ, ஔ are composed consistently).
    - Removes invisible copy-paste artifacts (BOM, soft hyphens, zero-width spaces,
      bidi marks) while preserving ZWJ/ZWNJ and all Tamil wording/punctuation.
    - Normalises line endings (CRLF/CR -> LF) and horizontal whitespace while
      preserving poetic line breaks (and stanza breaks when *preserve_blank_lines*
      is True).
    - Idempotent: ``normalize_tamil(normalize_tamil(s)) == normalize_tamil(s)``.
    """
    if not text:
        return ""

    # Standardise line endings first so line-by-line cleaning is consistent.
    unified = text.replace("\r\n", "\n").replace("\r", "\n")

    cleaned_lines = [normalize_line(line) for line in unified.split("\n")]
    joined = "\n".join(cleaned_lines).strip("\n")

    if not joined:
        return ""

    if preserve_blank_lines:
        return _EXCESS_BLANK_LINES_RE.sub("\n\n", joined)

    non_empty = [line for line in joined.split("\n") if line]
    return "\n".join(non_empty)


def main(argv: list[str] | None = None) -> int:
    args = argv if argv is not None else sys.argv[1:]
    if len(args) > 1:
        print("Usage: python -m tamil_lit_rag.normalize [path/to/file.txt]", file=sys.stderr)
        return 2

    if len(args) == 1:
        raw = Path(args[0]).read_text(encoding="utf-8")
    else:
        raw = sys.stdin.read()

    sys.stdout.write(normalize_tamil(raw) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
