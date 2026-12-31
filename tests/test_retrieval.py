"""Unit tests for BM25, dense vector search, and RRF hybrid retrieval."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from tamil_lit_rag.chunker import chunk_work_file  # noqa: E402
from tamil_lit_rag.retrieval import (  # noqa: E402
    BM25Index,
    HybridRetriever,
    VectorIndex,
    tokenize_tamil,
)

SOURCES_PATH = REPO_ROOT / "data" / "sources.json"
RAW_DIR = REPO_ROOT / "data" / "raw"


class TestHybridRetrievalBaseline(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.records = (
            chunk_work_file(RAW_DIR / "aathichoodi_sample.txt", work_id="aathichoodi", sources_path=SOURCES_PATH)
            + chunk_work_file(RAW_DIR / "thirukkural_sample.txt", work_id="thirukkural", sources_path=SOURCES_PATH)
            + chunk_work_file(RAW_DIR / "naladiyar_sample.txt", work_id="naladiyar", sources_path=SOURCES_PATH)
        )
        cls.retriever = HybridRetriever(cls.records)

    def test_tamil_tokeniser_preserves_words_and_builds_ngrams(self) -> None:
        words = tokenize_tamil("அறம் செய விரும்பு!")
        self.assertEqual(words, ["அறம்", "செய", "விரும்பு"])
        with_ngrams = tokenize_tamil("விரும்பு", include_char_ngrams=True)
        self.assertIn("விரும்பு", with_ngrams)
        self.assertGreater(len(with_ngrams), 1)

    def test_hybrid_query_returns_exact_aathichoodi_verse_with_source(self) -> None:
        results = self.retriever.search("சினம் ஆறுவது", top_k=3, mode="hybrid")
        self.assertGreaterEqual(len(results), 1)
        top = results[0]
        self.assertEqual(top.rank, 1)
        self.assertEqual(top.record.id, "aathichoodi:2")
        self.assertEqual(top.record.work, "Aathichoodi")
        self.assertIn("wikisource.org", top.record.source)
        self.assertIsNotNone(top.bm25_rank)
        self.assertIsNotNone(top.vector_rank)

    def test_modern_tamil_query_matches_thirukkural_via_commentary(self) -> None:
        # Query uses modern Tamil wording ('கடவுள்', 'எழுத்துக்கள்') present in commentary
        results = self.retriever.search("உலகம் கடவுள் எழுத்துக்கள்", top_k=3, mode="hybrid")
        self.assertGreaterEqual(len(results), 1)
        self.assertEqual(results[0].record.id, "thirukkural:1")

    def test_query_finds_naladiyar_wealth_quatrain(self) -> None:
        results = self.retriever.search("செல்வம் சகடக்கால் போல வரும்", top_k=3, mode="hybrid")
        self.assertGreaterEqual(len(results), 1)
        self.assertEqual(results[0].record.id, "naladiyar:2")

    def test_bm25_and_vector_modes_work_independently(self) -> None:
        bm25_res = self.retriever.search("மழை துப்பார்க்கு", top_k=3, mode="bm25")
        vec_res = self.retriever.search("மழை துப்பார்க்கு", top_k=3, mode="vector")
        self.assertEqual(bm25_res[0].record.id, "thirukkural:12")
        self.assertEqual(vec_res[0].record.id, "thirukkural:12")
        self.assertIsNotNone(bm25_res[0].bm25_rank)
        self.assertIsNone(bm25_res[0].vector_rank)
        self.assertIsNotNone(vec_res[0].vector_rank)
        self.assertIsNone(vec_res[0].bm25_rank)

    def test_empty_query_and_empty_corpus_return_empty_list(self) -> None:
        self.assertEqual(self.retriever.search("   ", top_k=5), [])
        empty = HybridRetriever([])
        self.assertEqual(empty.search("அறம்", top_k=5), [])
        self.assertEqual(BM25Index().search("அறம்"), [])
        self.assertEqual(VectorIndex().search("அறம்"), [])


if __name__ == "__main__":
    unittest.main()
