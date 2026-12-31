"""Unit tests for Recall@K, MRR, and the hand-made Tamil evaluation suite."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from tamil_lit_rag.chunker import chunk_work_file  # noqa: E402
from tamil_lit_rag.evaluate import (  # noqa: E402
    compare_modes,
    format_markdown_report,
    load_eval_questions,
    recall_at_k,
    reciprocal_rank,
)
from tamil_lit_rag.retrieval import HybridRetriever  # noqa: E402

SOURCES_PATH = REPO_ROOT / "data" / "sources.json"
RAW_DIR = REPO_ROOT / "data" / "raw"
QUESTIONS_PATH = REPO_ROOT / "eval" / "questions.jsonl"


class TestRetrievalEvaluation(unittest.TestCase):
    def test_recall_at_k_math(self) -> None:
        retrieved = ["a:1", "a:2", "a:3", "a:4"]
        self.assertEqual(recall_at_k(retrieved, ["a:1"], k=1), 1.0)
        self.assertEqual(recall_at_k(retrieved, ["a:3"], k=1), 0.0)
        self.assertEqual(recall_at_k(retrieved, ["a:3"], k=3), 1.0)
        self.assertEqual(recall_at_k(retrieved, ["a:2", "a:9"], k=3), 0.5)
        self.assertEqual(recall_at_k(retrieved, ["a:1"], k=0), 0.0)

    def test_reciprocal_rank_math(self) -> None:
        retrieved = ["a:1", "a:2", "a:3", "a:4"]
        self.assertEqual(reciprocal_rank(retrieved, ["a:1"]), 1.0)
        self.assertEqual(reciprocal_rank(retrieved, ["a:2"]), 0.5)
        self.assertEqual(reciprocal_rank(retrieved, ["a:4"]), 0.25)
        self.assertEqual(reciprocal_rank(retrieved, ["a:99"]), 0.0)

    def test_hand_made_questions_reference_valid_corpus_ids(self) -> None:
        records = (
            chunk_work_file(RAW_DIR / "aathichoodi_sample.txt", work_id="aathichoodi", sources_path=SOURCES_PATH)
            + chunk_work_file(RAW_DIR / "thirukkural_sample.txt", work_id="thirukkural", sources_path=SOURCES_PATH)
            + chunk_work_file(RAW_DIR / "naladiyar_sample.txt", work_id="naladiyar", sources_path=SOURCES_PATH)
        )
        valid_ids = {rec.id for rec in records}
        questions = load_eval_questions(QUESTIONS_PATH)

        self.assertGreaterEqual(len(questions), 15)
        works_covered = {q.work for q in questions}
        self.assertEqual(works_covered, {"Aathichoodi", "Thirukkural", "Naladiyar"})

        for q in questions:
            for rel_id in q.relevant_ids:
                self.assertIn(rel_id, valid_ids, f"Question {q.id} references unknown ID {rel_id}")

    def test_compare_modes_and_markdown_report(self) -> None:
        records = (
            chunk_work_file(RAW_DIR / "aathichoodi_sample.txt", work_id="aathichoodi", sources_path=SOURCES_PATH)
            + chunk_work_file(RAW_DIR / "thirukkural_sample.txt", work_id="thirukkural", sources_path=SOURCES_PATH)
            + chunk_work_file(RAW_DIR / "naladiyar_sample.txt", work_id="naladiyar", sources_path=SOURCES_PATH)
        )
        questions = load_eval_questions(QUESTIONS_PATH)
        retriever = HybridRetriever(records)

        summaries = compare_modes(retriever, questions, ks=(1, 3, 5))
        self.assertEqual([s.mode for s in summaries], ["bm25", "vector", "hybrid"])

        hybrid = summaries[2]
        self.assertGreaterEqual(hybrid.mrr, 0.8)
        self.assertGreaterEqual(hybrid.recall_at_k[3], 0.9)

        md = format_markdown_report(summaries, corpus_size=len(records))
        self.assertIn("Recall@1", md)
        self.assertIn("MRR", md)
        self.assertIn("`hybrid`", md)


if __name__ == "__main__":
    unittest.main()
