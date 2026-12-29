"""Record format and validation helpers for Tamil literary verse datasets."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Iterable

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


def _slugify(value: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", value.strip().lower()).strip("_")
    return slug or "work"


class VerseRecord(BaseModel):
    """Canonical record for a Tamil literary verse (or individual line)."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    id: str | None = Field(
        default=None,
        description=(
            "Stable unique identifier for the record, e.g. 'aathichoodi:1' "
            "or 'thirukkural:1:1'. Auto-generated if omitted."
        ),
    )
    work: str = Field(
        ...,
        min_length=1,
        description="Name of the literary work (e.g. 'Aathichoodi', 'Thirukkural').",
    )
    section: str | None = Field(
        default=None,
        description=(
            "Section, chapter, or hierarchy path within the work "
            "(e.g. 'uyir varukkam' or 'அறத்துப்பால் / பாயிரவியல் / கடவுள் வாழ்த்து')."
        ),
    )
    verse: int = Field(
        ...,
        ge=1,
        description="1-indexed verse number within the work.",
    )
    line: int | None = Field(
        default=None,
        ge=1,
        description=(
            "Optional 1-indexed line number when the record represents a single line "
            "of a multi-line verse. Leave null for full verse records."
        ),
    )
    lines: list[str] | None = Field(
        default=None,
        description=(
            "Ordered individual lines of the verse. Auto-populated from 'text' if omitted."
        ),
    )
    text: str = Field(
        ...,
        min_length=1,
        description="NFC-normalised Tamil literary text of the verse (or line).",
    )
    commentary: str | None = Field(
        default=None,
        description="Optional plain-Tamil or scholarly commentary / explanation.",
    )
    source: str = Field(
        ...,
        min_length=1,
        description="Source URL or citation where the text was obtained.",
    )
    licence: str = Field(
        ...,
        min_length=1,
        description="Reuse licence for the text and its source transcription.",
    )

    @field_validator("section", "commentary", mode="before")
    @classmethod
    def _empty_to_none(cls, value: str | None) -> str | None:
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("lines")
    @classmethod
    def _validate_lines(cls, value: list[str] | None) -> list[str] | None:
        if value is None:
            return None
        cleaned = [item.strip() for item in value if item.strip()]
        if not cleaned:
            raise ValueError("lines must contain at least one non-empty line when provided")
        return cleaned

    @model_validator(mode="after")
    def _populate_defaults(self) -> VerseRecord:
        if self.lines is None:
            self.lines = [ln.strip() for ln in self.text.splitlines() if ln.strip()]
        if self.id is None:
            base = f"{_slugify(self.work)}:{self.verse}"
            self.id = f"{base}:{self.line}" if self.line is not None else base
        return self


def load_records_jsonl(path: str | Path) -> list[VerseRecord]:
    """Read and validate VerseRecord entries from a UTF-8 JSONL file."""
    records: list[VerseRecord] = []
    file_path = Path(path)
    with file_path.open("r", encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                payload = json.loads(stripped)
                records.append(VerseRecord.model_validate(payload))
            except Exception as exc:
                raise ValueError(f"Invalid record at {file_path}:{line_number}: {exc}") from exc
    return records


def save_records_jsonl(records: Iterable[VerseRecord], path: str | Path) -> int:
    """Write VerseRecord entries to a UTF-8 JSONL file (preserving Tamil Unicode)."""
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with file_path.open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(json.dumps(record.model_dump(), ensure_ascii=False) + "\n")
            count += 1
    return count


def export_json_schema() -> dict:
    """Return the JSON Schema (Draft 2020-12) for VerseRecord."""
    schema = VerseRecord.model_json_schema()
    schema["$schema"] = "https://json-schema.org/draft/2020-12/schema"
    return schema


def main(argv: list[str] | None = None) -> int:
    args = argv if argv is not None else sys.argv[1:]
    if len(args) != 1:
        print("Usage: python -m tamil_lit_rag.schema <path/to/records.jsonl>", file=sys.stderr)
        return 2
    records = load_records_jsonl(args[0])
    print(f"Validated {len(records)} verse record(s) from {args[0]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
