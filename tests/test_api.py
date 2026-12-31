"""End-to-end API tests for preview, dataset build, query, export, and web screen."""

from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from tamil_lit_rag.api import create_app  # noqa: E402

SAMPLE_TEXT = """# உயிர் வருக்கம்
1. அறம் செய விரும்பு
2. ஆறுவது சினம்
3. இயல்வது கரவேல்
"""


class TestApiAndTestScreen(unittest.TestCase):
    def setUp(self) -> None:
        self.client = TestClient(create_app())

    def test_home_screen_and_health_endpoint(self) -> None:
        home = self.client.get("/")
        self.assertEqual(home.status_code, 200)
        self.assertIn("Tamil Literature RAG Datasets", home.text)

        health = self.client.get("/api/health")
        self.assertEqual(health.status_code, 200)
        self.assertEqual(health.json(), {"status": "ok", "datasets": 0})

    def test_preview_build_query_and_export_workflow(self) -> None:
        payload = {
            "work": "Aathichoodi",
            "text": SAMPLE_TEXT,
            "source": "https://ta.wikisource.org/wiki/ஆத்திசூடி",
            "licence": "Public Domain (text); CC BY-SA 4.0 (Tamil Wikisource)",
            "mode": "single_line",
        }

        # 1. Preview parsed verses
        preview = self.client.post("/api/preview", json=payload)
        self.assertEqual(preview.status_code, 200)
        self.assertEqual(preview.json()["count"], 3)
        self.assertEqual(preview.json()["records"][0]["text"], "அறம் செய விரும்பு")

        # 2. Build and index dataset
        built = self.client.post("/api/datasets", json=payload)
        self.assertEqual(built.status_code, 200)
        dataset_id = built.json()["dataset_id"]
        self.assertEqual(built.json()["count"], 3)

        # 3. Ask a question and receive ranked verses
        search = self.client.post(
            f"/api/datasets/{dataset_id}/query",
            json={"query": "சினம் ஆறுவது", "top_k": 3, "mode": "hybrid"},
        )
        self.assertEqual(search.status_code, 200)
        results = search.json()["results"]
        self.assertGreaterEqual(len(results), 1)
        self.assertEqual(results[0]["record"]["id"], "aathichoodi:2")
        self.assertEqual(results[0]["record"]["work"], "Aathichoodi")

        # 4. Export as UTF-8 JSONL (verses)
        exported = self.client.get(f"/api/datasets/{dataset_id}/export")
        self.assertEqual(exported.status_code, 200)
        lines = [ln for ln in exported.text.splitlines() if ln.strip()]
        self.assertEqual(len(lines), 3)
        parsed = json.loads(lines[0])
        self.assertEqual(parsed["text"], "அறம் செய விரும்பு")

        # 5. Export training triples JSONL
        exported_triples = self.client.get(f"/api/datasets/{dataset_id}/export-triples")
        self.assertEqual(exported_triples.status_code, 200)
        triple_lines = [ln for ln in exported_triples.text.splitlines() if ln.strip()]
        self.assertGreaterEqual(len(triple_lines), 3)
        first_triple = json.loads(triple_lines[0])
        self.assertIn("query", first_triple)
        self.assertIn("hard_negatives", first_triple)

    def test_missing_dataset_returns_404(self) -> None:
        res = self.client.post(
            "/api/datasets/does-not-exist/query",
            json={"query": "அறம்", "top_k": 3, "mode": "hybrid"},
        )
        self.assertEqual(res.status_code, 404)


if __name__ == "__main__":
    unittest.main()
