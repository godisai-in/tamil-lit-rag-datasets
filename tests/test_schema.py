"""Unit tests for the Tamil literary verse record schema."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

from pydantic import ValidationError

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from tamil_lit_rag.schema import (  # noqa: E402
    VerseRecord,
    export_json_schema,
    load_records_jsonl,
    save_records_jsonl,
)


class TestVerseRecordSchema(unittest.TestCase):
    def test_wiki_minimal_sample_record(self) -> None:
        raw = {
            "work": "Aathichoodi",
            "section": "uyir varukkam",
            "verse": 1,
            "text": "அறம் செய விரும்பு",
            "commentary": None,
            "source": "https://ta.wikisource.org/wiki/%E0%AE%86%E0%AE%A4%E0%AF%8D%E0%AE%A4%E0%AE%BF%E0%AE%9A%E0%AF%82%E0%AE%9F%E0%AE%BF",
            "licence": "Public Domain (text); CC BY-SA 4.0 (Tamil Wikisource)",
        }
        record = VerseRecord.model_validate(raw)
        self.assertEqual(record.id, "aathichoodi:1")
        self.assertIsNone(record.line)
        self.assertEqual(record.lines, ["அறம் செய விரும்பு"])
        self.assertIsNone(record.commentary)

    def test_multiline_record_auto_splits_lines(self) -> None:
        record = VerseRecord(
            work="Thirukkural",
            section="கடவுள் வாழ்த்து",
            verse=1,
            text="அகர முதல எழுத்தெல்லாம் ஆதி\nபகவன் முதற்றே உலகு.",
            source="Tamil Wikisource",
            licence="Public Domain",
        )
        self.assertEqual(record.id, "thirukkural:1")
        self.assertEqual(len(record.lines or []), 2)

    def test_line_level_record_id_includes_line(self) -> None:
        record = VerseRecord(
            work="Thirukkural",
            section="கடவுள் வாழ்த்து",
            verse=1,
            line=2,
            text="பகவன் முதற்றே உலகு.",
            source="Tamil Wikisource",
            licence="Public Domain",
        )
        self.assertEqual(record.id, "thirukkural:1:2")
        self.assertEqual(record.line, 2)

    def test_invalid_records_rejected(self) -> None:
        base = {
            "work": "Aathichoodi",
            "verse": 1,
            "text": "அறம் செய விரும்பு",
            "source": "Tamil Wikisource",
            "licence": "Public Domain",
        }
        with self.assertRaises(ValidationError):
            VerseRecord.model_validate({**base, "verse": 0})
        with self.assertRaises(ValidationError):
            VerseRecord.model_validate({**base, "line": 0})
        with self.assertRaises(ValidationError):
            VerseRecord.model_validate({**base, "text": "   "})
        with self.assertRaises(ValidationError):
            VerseRecord.model_validate({**base, "unknown_field": "nope"})

    def test_sample_jsonl_file_is_valid(self) -> None:
        sample_path = REPO_ROOT / "data" / "samples" / "verse_records.jsonl"
        records = load_records_jsonl(sample_path)
        self.assertGreaterEqual(len(records), 5)
        works = {record.work for record in records}
        self.assertEqual(works, {"Aathichoodi", "Thirukkural", "Naladiyar"})

    def test_jsonl_round_trip_preserves_tamil_text(self) -> None:
        sample_path = REPO_ROOT / "data" / "samples" / "verse_records.jsonl"
        original = load_records_jsonl(sample_path)
        with tempfile.TemporaryDirectory() as tmp_dir:
            out_path = Path(tmp_dir) / "roundtrip.jsonl"
            written = save_records_jsonl(original, out_path)
            self.assertEqual(written, len(original))
            reloaded = load_records_jsonl(out_path)
            self.assertEqual(reloaded, original)

    def test_exported_json_schema_matches_file(self) -> None:
        schema_path = REPO_ROOT / "schemas" / "verse_record.schema.json"
        stored = json.loads(schema_path.read_text(encoding="utf-8"))
        self.assertEqual(stored, export_json_schema())


if __name__ == "__main__":
    unittest.main()
