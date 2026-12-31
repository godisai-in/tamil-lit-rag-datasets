"""Unit tests for embedding fine-tuning and baseline-vs-finetuned comparison."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from tamil_lit_rag.chunker import chunk_work_file  # noqa: E402
from tamil_lit_rag.evaluate import EvalSummary, compare_modes, load_eval_questions  # noqa: E402
from tamil_lit_rag.finetune import (  # noqa: E402
    ContrastiveProjectionEmbedder,
    format_comparison_report,
    should_keep_finetuned,
    triples_to_training_rows,
)
from tamil_lit_rag.retrieval import CharNgramEmbedder, HybridRetriever  # noqa: E402
from tamil_lit_rag.triples import load_triples_jsonl  # noqa: E402

SOURCES_PATH = REPO_ROOT / "data" / "sources.json"
RAW_DIR = REPO_ROOT / "data" / "raw"
CHECKED_TRIPLES = REPO_ROOT / "data" / "samples" / "training_triples_checked.jsonl"
QUESTIONS_PATH = REPO_ROOT / "eval" / "questions.jsonl"


class TestEmbeddingFinetuning(unittest.TestCase):
    def test_triples_to_training_rows_and_e5_prefixes(self) -> None:
        triples = load_triples_jsonl(CHECKED_TRIPLES)
        plain_rows = triples_to_training_rows(triples, e5_prefixes=False)
        e5_rows = triples_to_training_rows(triples, e5_prefixes=True)

        self.assertEqual(len(plain_rows), sum(len(t.hard_negatives) for t in triples))
        self.assertTrue(e5_rows[0].query.startswith("query: "))
        self.assertTrue(e5_rows[0].positive.startswith("passage: "))
        self.assertTrue(e5_rows[0].negative.startswith("passage: "))

    def test_should_keep_finetuned_gate(self) -> None:
        base = EvalSummary("vector", 10, mrr=0.70, recall_at_k={1: 0.6, 3: 0.8}, outcomes=[])
        better = EvalSummary("vector", 10, mrr=0.82, recall_at_k={1: 0.7, 3: 0.9}, outcomes=[])
        same = EvalSummary("vector", 10, mrr=0.70, recall_at_k={1: 0.6, 3: 0.8}, outcomes=[])
        worse = EvalSummary("vector", 10, mrr=0.65, recall_at_k={1: 0.5, 3: 0.8}, outcomes=[])

        self.assertTrue(should_keep_finetuned(base, better))
        self.assertFalse(should_keep_finetuned(base, same))
        self.assertFalse(should_keep_finetuned(base, worse))

    def test_torch_contrastive_projection_trains_and_generates_comparison_report(self) -> None:
        records = (
            chunk_work_file(RAW_DIR / "aathichoodi_sample.txt", work_id="aathichoodi", sources_path=SOURCES_PATH)
            + chunk_work_file(RAW_DIR / "thirukkural_sample.txt", work_id="thirukkural", sources_path=SOURCES_PATH)
            + chunk_work_file(RAW_DIR / "naladiyar_sample.txt", work_id="naladiyar", sources_path=SOURCES_PATH)
        )
        triples = load_triples_jsonl(CHECKED_TRIPLES)
        questions = load_eval_questions(QUESTIONS_PATH)

        adapter = ContrastiveProjectionEmbedder(CharNgramEmbedder(), epochs=15, lr=1e-2)
        corpus_texts = [
            "\n".join(p for p in (r.text, r.commentary, r.section) if p)
            for r in records
        ]
        losses = adapter.train_on_triples(corpus_texts, triples)
        self.assertEqual(len(losses), 15)
        self.assertLess(losses[-1], losses[0])

        # Output vectors remain L2-normalised
        q_vec = adapter.encode_query("அறம் செய விரும்பு")
        self.assertAlmostEqual(float(np.linalg.norm(q_vec)), 1.0, places=4)

        base_summaries = compare_modes(HybridRetriever(records), questions, ks=(1, 3, 5))
        ft_summaries = compare_modes(
            HybridRetriever(records, embedder=adapter), questions, ks=(1, 3, 5)
        )
        report = format_comparison_report(
            base_summaries,
            ft_summaries,
            base_label="CharNgramEmbedder",
            finetuned_label="ContrastiveProjectionEmbedder",
            num_triples=len(triples),
            corpus_size=len(records),
            loss_summary=f"{losses[0]:.4f} -> {losses[-1]:.4f}",
        )
        self.assertIn("Embedding Fine-Tuning vs. Baseline Report", report)
        self.assertIn("Decision (Wiki Principle #5)", report)
        self.assertIn("Delta", report)


if __name__ == "__main__":
    unittest.main()
