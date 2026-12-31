"""Unit tests for training triple generation, hard-negative mining, and hand-checked sample."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

from pydantic import ValidationError

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from tamil_lit_rag.chunker import chunk_work_file  # noqa: E402
from tamil_lit_rag.triples import (  # noqa: E402
    TrainingTriple,
    generate_triples,
    load_triples_jsonl,
    save_triples_jsonl,
)

SOURCES_PATH = REPO_ROOT / "data" / "sources.json"
RAW_DIR = REPO_ROOT / "data" / "raw"
CHECKED_SAMPLE = REPO_ROOT / "data" / "samples" / "training_triples_checked.jsonl"


class TestTrainingTriples(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.records = (
            chunk_work_file(RAW_DIR / "aathichoodi_sample.txt", work_id="aathichoodi", sources_path=SOURCES_PATH)
            + chunk_work_file(RAW_DIR / "thirukkural_sample.txt", work_id="thirukkural", sources_path=SOURCES_PATH)
            + chunk_work_file(RAW_DIR / "naladiyar_sample.txt", work_id="naladiyar", sources_path=SOURCES_PATH)
        )

    def test_generate_triples_has_no_leakage_and_covers_all_works(self) -> None:
        triples = generate_triples(self.records, num_negatives=2)
        self.assertGreaterEqual(len(triples), len(self.records))
        self.assertEqual({t.work for t in triples}, {"Aathichoodi", "Thirukkural", "Naladiyar"})

        for triple in triples:
            self.assertEqual(len(triple.hard_negatives), 2)
            self.assertNotIn(triple.positive_id, triple.hard_negative_ids)
            self.assertNotIn(triple.positive, triple.hard_negatives)
            self.assertEqual(len(set(triple.hard_negative_ids)), 2)

        # Thirukkural #1 has commentary, so it should generate >1 query (including commentary-based)
        kural_one_triples = [t for t in triples if t.positive_id == "thirukkural:1"]
        self.assertGreaterEqual(len(kural_one_triples), 2)

    def test_leakage_validator_rejects_positive_in_negatives(self) -> None:
        with self.assertRaises(ValidationError):
            TrainingTriple(
                id="bad:1",
                query="அறம்",
                positive="அறம் செய விரும்பு",
                hard_negatives=["அறம் செய விரும்பு"],
                positive_id="aathichoodi:1",
                hard_negative_ids=["aathichoodi:1"],
                work="Aathichoodi",
            )

    def test_hand_checked_sample_is_valid_and_verified(self) -> None:
        triples = load_triples_jsonl(CHECKED_SAMPLE)
        self.assertEqual(len(triples), 10)
        self.assertEqual({t.work for t in triples}, {"Aathichoodi", "Thirukkural", "Naladiyar"})
        self.assertTrue(all(t.hand_checked for t in triples))

    def test_jsonl_round_trip(self) -> None:
        triples = generate_triples(self.records[:5], num_negatives=2)
        with tempfile.TemporaryDirectory() as tmp_dir:
            out_path = Path(tmp_dir) / "triples.jsonl"
            written = save_triples_jsonl(triples, out_path)
            self.assertEqual(written, len(triples))
            reloaded = load_triples_jsonl(out_path)
            self.assertEqual(reloaded, triples)


if __name__ == "__main__":
    unittest.main()
