"""End-to-end tests for the Tamil Literature RAG dataset pipeline."""

import sys
import unittest
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC_DIR))

from tamil_lit_rag.normalizer import normalize_tamil_text
from tamil_lit_rag.chunker import chunk_literature
from tamil_lit_rag.dataset_builder import generate_training_triples
from tamil_lit_rag.retriever import HybridRetriever
from tamil_lit_rag.evaluator import (
    evaluate_all_modes,
    evaluate_manual_suite,
    load_manual_queries,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
MANUAL_QUERIES_PATH = PROJECT_ROOT / "data" / "eval" / "manual_queries.jsonl"
AATHICHOODI_PATH = RAW_DIR / "aathichoodi_sample.txt"
THIRUKKURAL_PATH = RAW_DIR / "thirukkural_sample.txt"
NALADIYAR_PATH = RAW_DIR / "naladiyar_sample.txt"


class TestTamilLitPipeline(unittest.TestCase):
    def setUp(self) -> None:
        self.raw_text = AATHICHOODI_PATH.read_text(encoding="utf-8")

    def test_unicode_nfc_normalization(self) -> None:
        dirty = "  அறம்\u200b   செய\u200c விரும்பு \r\n\r\n\r\n  "
        cleaned = normalize_tamil_text(dirty)
        self.assertEqual(cleaned, "அறம் செய விரும்பு")

    def test_structure_aware_chunking_aathichoodi(self) -> None:
        records = chunk_literature(self.raw_text, work="Aathichoodi")
        self.assertEqual(len(records), 18)
        self.assertEqual(records[0].verse, 1)
        self.assertIn("அறம் செய விரும்பு", records[0].text)
        self.assertIsNotNone(records[0].commentary)
        self.assertIn("உயிர் வருக்கம்", records[0].section)
        self.assertIn("உயிர்மெய் வருக்கம்", records[-1].section)

    def test_structure_aware_chunking_thirukkural_couplets(self) -> None:
        text = THIRUKKURAL_PATH.read_text(encoding="utf-8")
        records = chunk_literature(text, work="Thirukkural")
        self.assertEqual(len(records), 9)
        self.assertIn("\n", records[0].text)  # Preserves 2-line couplet structure
        self.assertEqual(records[3].verse, 71)
        self.assertIsNotNone(records[3].commentary)
        sections = list(dict.fromkeys(r.section for r in records))
        self.assertEqual(len(sections), 3)

        retriever = HybridRetriever()
        retriever.index(records)
        hits = retriever.search("கல்வி சிறந்த செல்வம்", top_k=3, mode="hybrid")
        self.assertEqual(hits[0].record.verse, 400)

    def test_structure_aware_chunking_naladiyar_stanzas(self) -> None:
        text = NALADIYAR_PATH.read_text(encoding="utf-8")
        records = chunk_literature(text, work="Naladiyar")
        self.assertEqual(len(records), 6)
        self.assertEqual(len(records[0].text.split("\n")), 4)  # Preserves 4-line venba
        self.assertEqual(records[2].verse, 131)
        self.assertIsNotNone(records[2].commentary)

        retriever = HybridRetriever()
        retriever.index(records)
        hits = retriever.search("நல்லோரின் நட்பு செல்வம் நிலையற்றது", top_k=3, mode="hybrid")
        self.assertIn(hits[0].record.verse, {1, 2})

    def test_training_triples_and_hard_negatives(self) -> None:
        records = chunk_literature(self.raw_text, work="Aathichoodi")
        triples = generate_training_triples(records, num_hard_negatives=3, questions_per_verse=2)
        self.assertEqual(len(triples), 36)
        for t in triples:
            self.assertNotIn(t.positive_id, t.hard_negative_ids)
            self.assertEqual(len(t.hard_negative_ids), 3)

    def test_hybrid_retriever_and_evaluation(self) -> None:
        records = chunk_literature(self.raw_text, work="Aathichoodi")
        triples = generate_training_triples(records, num_hard_negatives=3, questions_per_verse=2)
        retriever = HybridRetriever()
        retriever.index(records)

        results = retriever.search("கோபத்தைத் தணித்துக் கொள்ள வேண்டும்", top_k=3, mode="hybrid")
        self.assertEqual(len(results), 3)
        self.assertIn("ஆறுவது சினம்", results[0].record.text)

        metrics = evaluate_all_modes(retriever, triples)
        for mode in ("bm25", "vector", "hybrid"):
            self.assertGreater(metrics[mode].recall_at_5, 0.5)
            self.assertGreater(metrics[mode].mrr, 0.4)

    def test_manual_queries_benchmark_all_works(self) -> None:
        queries = load_manual_queries(MANUAL_QUERIES_PATH)
        self.assertEqual(len(queries), 24)

        all_records = (
            chunk_literature(AATHICHOODI_PATH.read_text(encoding="utf-8"), work="Aathichoodi")
            + chunk_literature(THIRUKKURAL_PATH.read_text(encoding="utf-8"), work="Thirukkural")
            + chunk_literature(NALADIYAR_PATH.read_text(encoding="utf-8"), work="Naladiyar")
        )
        retriever = HybridRetriever()
        retriever.index(all_records)
        metrics, outcomes = evaluate_manual_suite(retriever, queries)

        # Every manual query must resolve to a real verse in our 3 sample works
        self.assertEqual(len(outcomes), 24)
        for mode in ("bm25", "vector", "hybrid"):
            self.assertEqual(metrics[mode].num_queries, 24)


if __name__ == "__main__":
    unittest.main()
