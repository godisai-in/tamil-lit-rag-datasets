"""Unit tests for the structure-aware Tamil literary chunker across all 3 works."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from tamil_lit_rag.chunker import chunk_text, chunk_work_file  # noqa: E402
from tamil_lit_rag.normalize import is_nfc  # noqa: E402

SOURCES_PATH = REPO_ROOT / "data" / "sources.json"
RAW_DIR = REPO_ROOT / "data" / "raw"


class TestStructureAwareChunker(unittest.TestCase):
    def test_aathichoodi_single_line_and_sections(self) -> None:
        records = chunk_work_file(
            RAW_DIR / "aathichoodi_sample.txt",
            work_id="aathichoodi",
            sources_path=SOURCES_PATH,
        )
        self.assertEqual(len(records), 8)

        # First section: உயிர் வருக்கம் (verses 1..5)
        self.assertEqual(records[0].id, "aathichoodi:1")
        self.assertEqual(records[0].section, "உயிர் வருக்கம்")
        self.assertEqual(records[0].text, "அறம் செய விரும்பு")
        self.assertEqual(records[0].lines, ["அறம் செய விரும்பு"])
        self.assertEqual(records[4].verse, 5)
        self.assertEqual(records[4].section, "உயிர் வருக்கம்")

        # Second section: உயிர்மெய் வருக்கம் (verses 14..16)
        self.assertEqual(records[5].verse, 14)
        self.assertEqual(records[5].section, "உயிர்மெய் வருக்கம்")
        self.assertEqual(records[5].text, "கடிவது மற")

        # Provenance inherited from data/sources.json
        for rec in records:
            self.assertEqual(rec.work, "Aathichoodi")
            self.assertIn("wikisource.org", rec.source)
            self.assertIn("Public Domain", rec.licence)
            self.assertTrue(is_nfc(rec.text))

    def test_thirukkural_couplets_hierarchy_and_commentary(self) -> None:
        records = chunk_work_file(
            RAW_DIR / "thirukkural_sample.txt",
            work_id="thirukkural",
            sources_path=SOURCES_PATH,
        )
        self.assertEqual(len(records), 4)

        # Verse 1 keeps both lines intact and attaches inline commentary separately
        first = records[0]
        self.assertEqual(first.id, "thirukkural:1")
        self.assertEqual(first.section, "அறத்துப்பால் / பாயிரவியல் / கடவுள் வாழ்த்து")
        self.assertEqual(len(first.lines or []), 2)
        self.assertIsNotNone(first.commentary)
        self.assertIn("அகரத்தை", first.commentary or "")

        # Verse 11 switches chapter while keeping parent Paal & Iyal
        third = records[2]
        self.assertEqual(third.verse, 11)
        self.assertEqual(third.section, "அறத்துப்பால் / பாயிரவியல் / வான்சிறப்பு")
        self.assertEqual(len(third.lines or []), 2)
        self.assertIsNone(third.commentary)

    def test_naladiyar_four_line_quatrains(self) -> None:
        records = chunk_work_file(
            RAW_DIR / "naladiyar_sample.txt",
            work_id="naladiyar",
            sources_path=SOURCES_PATH,
        )
        self.assertEqual(len(records), 3)

        for rec in records:
            self.assertEqual(rec.work, "Naladiyar")
            self.assertEqual(len(rec.lines or []), 4)
            self.assertTrue(is_nfc(rec.text))

        self.assertEqual(records[0].section, "அறத்துப்பால் / துறவறவியல் / செல்வம் நிலையாமை")
        self.assertEqual(records[2].verse, 11)
        self.assertEqual(records[2].section, "அறத்துப்பால் / துறவறவியல் / இளமை நிலையாமை")

    def test_fixed_lines_mode_never_crosses_section_boundary(self) -> None:
        unspaced_couplets = (
            "== கடவுள் வாழ்த்து ==\n"
            "அகர முதல எழுத்தெல்லாம் ஆதி\n"
            "பகவன் முதற்றே உலகு.\n"
            "கற்றதனால் ஆய பயனென்கொல் வாலறிவன்\n"
            "நற்றாள் தொழாஅர் எனின்.\n"
            "== வான்சிறப்பு ==\n"
            "வான்நின்று உலகம் வழங்கி வருதலால்\n"
            "தான்அமிழ்தம் என்றுணரற் பாற்று.\n"
        )
        records = chunk_text(
            unspaced_couplets,
            work="Thirukkural",
            source="Tamil Wikisource",
            licence="Public Domain",
            mode="fixed_lines",
            lines_per_verse=2,
        )
        self.assertEqual(len(records), 3)
        self.assertEqual(records[0].section, "கடவுள் வாழ்த்து")
        self.assertEqual(records[1].section, "கடவுள் வாழ்த்து")
        self.assertEqual(records[2].section, "வான்சிறப்பு")
        self.assertTrue(all(len(r.lines or []) == 2 for r in records))

    def test_auto_increments_unnumbered_verses_and_handles_empty_input(self) -> None:
        self.assertEqual(
            chunk_text("   \n\n  ", work="Empty", source="s", licence="MIT"),
            [],
        )
        raw = "[உயிர் வருக்கம்]\nஅறம் செய விரும்பு\nஆறுவது சினம்\n"
        records = chunk_text(
            raw,
            work="Aathichoodi",
            source="Tamil Wikisource",
            licence="Public Domain",
            mode="single_line",
        )
        self.assertEqual([r.verse for r in records], [1, 2])
        self.assertEqual(records[0].section, "உயிர் வருக்கம்")


if __name__ == "__main__":
    unittest.main()
