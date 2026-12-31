"""Unicode normalization and safe cleaning for Tamil literary texts.

Preserves original literary wording while standardizing Unicode to NFC
and stripping invisible control characters that break tokenization and matching.
"""

import re
import unicodedata

# Zero-width and BOM characters commonly introduced by copy-pasting from PDFs/web
_INVISIBLE_CHARS_RE = re.compile(r"[\u200B\u200C\u200D\u200E\u200F\uFEFF\u00AD]")
# Normalize multiple spaces/tabs on the same line without destroying line breaks
_HORIZONTAL_SPACE_RE = re.compile(r"[ \t\r\f\v]+")
# Collapse 3+ consecutive newlines down to 2 (preserve blank-line stanza separators)
_EXCESS_NEWLINES_RE = re.compile(r"\n{3,}")


def normalize_tamil_text(text: str) -> str:
    """Apply NFC normalization and safe whitespace cleanup without altering wording."""
    if not text:
        return ""
    # Normalize line endings first
    cleaned = text.replace("\r\n", "\n").replace("\r", "\n")
    # Remove invisible formatting characters
    cleaned = _INVISIBLE_CHARS_RE.sub("", cleaned)
    # Apply Unicode NFC so Tamil vowel signs (உயிர்மெய்) have canonical codepoint order
    cleaned = unicodedata.normalize("NFC", cleaned)
    # Clean horizontal spacing per line
    lines = [_HORIZONTAL_SPACE_RE.sub(" ", line).strip() for line in cleaned.split("\n")]
    cleaned = "\n".join(lines)
    # Collapse excessive blank lines
    cleaned = _EXCESS_NEWLINES_RE.sub("\n\n", cleaned).strip()
    return cleaned


def slugify_identifier(text: str) -> str:
    """Create a stable ASCII/Unicode-safe slug for record IDs."""
    text = normalize_tamil_text(text).lower()
    text = re.sub(r"[^\w\u0B80-\u0BFF]+", "-", text, flags=re.UNICODE)
    return text.strip("-") or "general"
