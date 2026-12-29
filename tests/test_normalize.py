"""Unit tests for Tamil Unicode normalisation and lossless text cleaning."""

from __future__ import annotations

import sys
import unicodedata
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from tamil_lit_rag.normalize import is_nfc, normalize_line, normalize_tamil  # noqa: E402


class TestTamilNormalization(unittest.TestCase):
    def test_composes_decomposed_tamil_vowel_signs_to_nfc(self) -> None:
        # NFD decomposes two-part Tamil vowel signs: கொ, கோ, கௌ, ஔ
        composed = "கொன்றை கோன் கௌதமர் ஔவையார்"
        decomposed = unicodedata.normalize("NFD", composed)
        self.assertNotEqual(composed, decomposed)
        self.assertFalse(is_nfc(decomposed))

        result = normalize_tamil(decomposed)
        self.assertEqual(result, composed)
        self.assertTrue(is_nfc(result))

    def test_preserves_authentic_literary_wording_and_punctuation(self) -> None:
        verses = (
            "அறம் செய விரும்பு\n\n"
            "அகர முதல எழுத்தெல்லாம் ஆதி\n"
            "பகவன் முதற்றே உலகு.\n\n"
            "அறுசுவை உண்டி அமர்ந்தில்லாள் ஊட்ட\n"
            "மறுசிகை நீக்கி உண்டாரும் - வறிஞராய்ச்\n"
            "சென்றிரப்பர் ஓரிடத்துக் கூழெனின் செல்வமொன்று\n"
            "உண்டாக வைக்கற்பாற் றன்று."
        )
        self.assertEqual(normalize_tamil(verses), verses)

    def test_preserves_aytham_and_zwj_sequences(self) -> None:
        # ஃ (Aytham) and ஸ்ரீ with ZWJ must remain intact
        text = "அஃது ஸ்ரீ\u200dரங்கம்"
        self.assertEqual(normalize_tamil(text), unicodedata.normalize("NFC", text))

    def test_strips_invisible_copy_paste_noise(self) -> None:
        dirty = "\ufeffஅறம்\u200b செய\u00ad \u200eவிரும்பு\u200f\u2060"
        self.assertEqual(normalize_tamil(dirty), "அறம் செய விரும்பு")

    def test_normalises_line_endings_and_whitespace_keeping_verse_breaks(self) -> None:
        messy = (
            "\r\n  அகர\u00a0\u00a0முதல\t\tஎழுத்தெல்லாம்   ஆதி  \r\n"
            "  பகவன்   முதற்றே\u2009உலகு.  \r\n\r\n\r\n\r\n"
            "  கற்க   கசடற  \r"
        )
        expected = (
            "அகர முதல எழுத்தெல்லாம் ஆதி\n"
            "பகவன் முதற்றே உலகு.\n\n"
            "கற்க கசடற"
        )
        self.assertEqual(normalize_tamil(messy), expected)

    def test_preserve_blank_lines_false_removes_empty_lines(self) -> None:
        text = "அறம் செய விரும்பு\n\nஆறுவது சினம்\n\n"
        self.assertEqual(
            normalize_tamil(text, preserve_blank_lines=False),
            "அறம் செய விரும்பு\nஆறுவது சினம்",
        )

    def test_idempotent_on_real_and_noisy_inputs(self) -> None:
        samples = [
            "",
            "   \n\t  ",
            unicodedata.normalize("NFD", "ஔவையார்\u00a0ஆத்திசூடி\r\n\r\n\r\n\ufeffஅறம்   செய"),
        ]
        for sample in samples:
            once = normalize_tamil(sample)
            twice = normalize_tamil(once)
            self.assertEqual(once, twice)

    def test_normalize_line_handles_empty_and_spacing(self) -> None:
        self.assertEqual(normalize_line(""), "")
        self.assertEqual(normalize_line("  \ufeffஆறுவது\u00a0\tசினம்  "), "ஆறுவது சினம்")


if __name__ == "__main__":
    unittest.main()
