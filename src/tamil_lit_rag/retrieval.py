"""Hybrid retrieval baseline: Tamil-aware BM25 + dense vector search + RRF fusion."""

from __future__ import annotations

import argparse
import math
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Protocol, Sequence

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from tamil_lit_rag.chunker import chunk_work_file
from tamil_lit_rag.normalize import normalize_tamil
from tamil_lit_rag.schema import VerseRecord, load_records_jsonl

SearchMode = Literal["hybrid", "bm25", "vector"]

# Matches Tamil script words (including vowel signs & pulli) and Latin/digit tokens
_TOKEN_RE = re.compile(r"[\u0B80-\u0BFF]+|[A-Za-z0-9]+")


def tokenize_tamil(text: str, *, include_char_ngrams: bool = False) -> list[str]:
    """Tokenise NFC-normalised Tamil text into words (and optional character n-grams).

    Tamil is agglutinative (e.g. 'அறத்தை' vs 'அறம்'); optional character n-grams
    help lexical BM25 match inflected word forms without a heavy stemmer.
    """
    normalized = normalize_tamil(text, preserve_blank_lines=False).lower()
    words = _TOKEN_RE.findall(normalized)
    if not include_char_ngrams:
        return words

    tokens = list(words)
    for word in words:
        if len(word) >= 4:
            for n in (3, 4):
                if len(word) >= n:
                    tokens.extend(f"#{word[i:i + n]}#" for i in range(len(word) - n + 1))
    return tokens


def build_indexable_text(record: VerseRecord) -> str:
    """Combine verse text, optional commentary, and section for indexing."""
    parts = [record.text]
    if record.commentary:
        parts.append(record.commentary)
    if record.section:
        parts.append(record.section)
    return "\n".join(parts)


class Embedder(Protocol):
    """Protocol for dense text embedders used by VectorIndex."""

    def fit(self, passages: Sequence[str]) -> None: ...

    def encode_passages(self, passages: Sequence[str]) -> np.ndarray: ...

    def encode_query(self, query: str) -> np.ndarray: ...


class CharNgramEmbedder:
    """Offline, deterministic dense vector embedder using L2-normalised char n-grams.

    Useful for fast unit tests, CI, and CPU-only runs without downloading large
    Hugging Face weights, while preserving morphological overlap in Tamil.
    """

    def __init__(self, ngram_range: tuple[int, int] = (2, 5), max_features: int = 8192) -> None:
        self._vectorizer = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=ngram_range,
            max_features=max_features,
            norm="l2",
            sublinear_tf=True,
        )
        self._fitted = False

    def fit(self, passages: Sequence[str]) -> None:
        cleaned = [normalize_tamil(p, preserve_blank_lines=False) for p in passages]
        self._vectorizer.fit(cleaned)
        self._fitted = True

    def encode_passages(self, passages: Sequence[str]) -> np.ndarray:
        if not self._fitted:
            self.fit(passages)
        cleaned = [normalize_tamil(p, preserve_blank_lines=False) for p in passages]
        return self._vectorizer.transform(cleaned).toarray().astype(np.float32)

    def encode_query(self, query: str) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("CharNgramEmbedder must be fitted before encoding queries.")
        cleaned = normalize_tamil(query, preserve_blank_lines=False)
        return self._vectorizer.transform([cleaned]).toarray().astype(np.float32)[0]


class SentenceTransformerEmbedder:
    """Multilingual Hugging Face embedding backend (e.g. intfloat/multilingual-e5-small)."""

    def __init__(self, model_name: str = "intfloat/multilingual-e5-small") -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise ImportError(
                "sentence-transformers is required for SentenceTransformerEmbedder. "
                "Install with: pip install 'tamil-lit-rag[ml]'"
            ) from exc

        self.model_name = model_name
        self._is_e5 = "e5" in model_name.lower()
        self._model = SentenceTransformer(model_name)

    def fit(self, passages: Sequence[str]) -> None:
        # Pretrained models require no corpus fitting.
        return None

    def encode_passages(self, passages: Sequence[str]) -> np.ndarray:
        cleaned = [normalize_tamil(p, preserve_blank_lines=False) for p in passages]
        if self._is_e5:
            cleaned = [f"passage: {p}" for p in cleaned]
        vectors = self._model.encode(cleaned, normalize_embeddings=True, convert_to_numpy=True)
        return np.asarray(vectors, dtype=np.float32)

    def encode_query(self, query: str) -> np.ndarray:
        cleaned = normalize_tamil(query, preserve_blank_lines=False)
        if self._is_e5:
            cleaned = f"query: {cleaned}"
        vector = self._model.encode([cleaned], normalize_embeddings=True, convert_to_numpy=True)[0]
        return np.asarray(vector, dtype=np.float32)


class BM25Index:
    """Okapi BM25 lexical index tailored for Tamil verse retrieval."""

    def __init__(
        self,
        *,
        k1: float = 1.5,
        b: float = 0.75,
        include_char_ngrams: bool = True,
    ) -> None:
        self.k1 = k1
        self.b = b
        self.include_char_ngrams = include_char_ngrams
        self._doc_freqs: list[Counter[str]] = []
        self._doc_lens: list[int] = []
        self._avgdl: float = 0.0
        self._idf: dict[str, float] = {}

    def index(self, texts: Sequence[str]) -> None:
        self._doc_freqs = []
        self._doc_lens = []
        df: Counter[str] = Counter()

        for text in texts:
            tokens = tokenize_tamil(text, include_char_ngrams=self.include_char_ngrams)
            tf = Counter(tokens)
            self._doc_freqs.append(tf)
            self._doc_lens.append(len(tokens))
            for term in tf:
                df[term] += 1

        n_docs = len(texts)
        self._avgdl = (sum(self._doc_lens) / n_docs) if n_docs else 0.0
        self._idf = {
            term: math.log(1.0 + (n_docs - freq + 0.5) / (freq + 0.5))
            for term, freq in df.items()
        }

    def search(self, query: str, top_k: int = 10) -> list[tuple[int, float]]:
        if not self._doc_freqs or top_k <= 0:
            return []

        q_tokens = tokenize_tamil(query, include_char_ngrams=self.include_char_ngrams)
        if not q_tokens:
            return []

        scores: list[tuple[int, float]] = []
        avgdl = self._avgdl or 1.0

        for idx, tf in enumerate(self._doc_freqs):
            doc_len = self._doc_lens[idx]
            score = 0.0
            for term in q_tokens:
                freq = tf.get(term, 0)
                if freq == 0:
                    continue
                idf = self._idf.get(term, 0.0)
                denom = freq + self.k1 * (1.0 - self.b + self.b * (doc_len / avgdl))
                score += idf * (freq * (self.k1 + 1.0)) / denom
            if score > 0.0:
                scores.append((idx, score))

        scores.sort(key=lambda item: (-item[1], item[0]))
        return scores[:top_k]


class VectorIndex:
    """Exact cosine-similarity dense vector index backed by L2-normalised NumPy arrays."""

    def __init__(self, embedder: Embedder | None = None) -> None:
        self.embedder: Embedder = embedder or CharNgramEmbedder()
        self._matrix: np.ndarray | None = None

    def index(self, texts: Sequence[str]) -> None:
        if not texts:
            self._matrix = None
            return
        self.embedder.fit(texts)
        vectors = self.embedder.encode_passages(texts)
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        self._matrix = (vectors / norms).astype(np.float32)

    def search(self, query: str, top_k: int = 10) -> list[tuple[int, float]]:
        if self._matrix is None or top_k <= 0:
            return []
        q_vec = self.embedder.encode_query(query)
        q_norm = float(np.linalg.norm(q_vec))
        if q_norm == 0.0:
            return []
        q_vec = (q_vec / q_norm).astype(np.float32)
        sims = self._matrix @ q_vec
        ranked_indices = np.argsort(-sims)[:top_k]
        return [(int(i), float(sims[i])) for i in ranked_indices if sims[i] > 0.0]


@dataclass(frozen=True)
class SearchResult:
    """A single ranked verse returned by the retriever."""

    rank: int
    score: float
    record: VerseRecord
    bm25_rank: int | None = None
    vector_rank: int | None = None


class HybridRetriever:
    """Combines BM25 lexical search and dense vector search using Reciprocal Rank Fusion."""

    def __init__(
        self,
        records: Sequence[VerseRecord],
        *,
        embedder: Embedder | None = None,
        rrf_k: int = 60,
        bm25_weight: float = 1.0,
        vector_weight: float = 1.0,
    ) -> None:
        self.records: list[VerseRecord] = list(records)
        self.rrf_k = rrf_k
        self.bm25_weight = bm25_weight
        self.vector_weight = vector_weight

        corpus = [build_indexable_text(rec) for rec in self.records]
        self.bm25 = BM25Index(include_char_ngrams=True)
        self.vector = VectorIndex(embedder=embedder)

        self.bm25.index(corpus)
        self.vector.index(corpus)

    def search(
        self,
        query: str,
        *,
        top_k: int = 5,
        mode: SearchMode = "hybrid",
    ) -> list[SearchResult]:
        if not self.records or not query.strip() or top_k <= 0:
            return []

        if mode == "bm25":
            hits = self.bm25.search(query, top_k=top_k)
            return [
                SearchResult(rank=r, score=score, record=self.records[idx], bm25_rank=r)
                for r, (idx, score) in enumerate(hits, start=1)
            ]

        if mode == "vector":
            hits = self.vector.search(query, top_k=top_k)
            return [
                SearchResult(rank=r, score=score, record=self.records[idx], vector_rank=r)
                for r, (idx, score) in enumerate(hits, start=1)
            ]

        # Hybrid: Reciprocal Rank Fusion (RRF) over both ranked lists
        candidate_k = min(len(self.records), max(top_k * 3, 20))
        bm25_hits = self.bm25.search(query, top_k=candidate_k)
        vector_hits = self.vector.search(query, top_k=candidate_k)

        bm25_ranks = {idx: rank for rank, (idx, _) in enumerate(bm25_hits, start=1)}
        vector_ranks = {idx: rank for rank, (idx, _) in enumerate(vector_hits, start=1)}

        fused_scores: dict[int, float] = {}
        for idx, rank in bm25_ranks.items():
            fused_scores[idx] = fused_scores.get(idx, 0.0) + self.bm25_weight / (self.rrf_k + rank)
        for idx, rank in vector_ranks.items():
            fused_scores[idx] = fused_scores.get(idx, 0.0) + self.vector_weight / (self.rrf_k + rank)

        ordered = sorted(fused_scores.items(), key=lambda item: (-item[1], item[0]))[:top_k]
        return [
            SearchResult(
                rank=r,
                score=score,
                record=self.records[idx],
                bm25_rank=bm25_ranks.get(idx),
                vector_rank=vector_ranks.get(idx),
            )
            for r, (idx, score) in enumerate(ordered, start=1)
        ]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Query Tamil literary verses with BM25 + vector hybrid search."
    )
    parser.add_argument("--query", required=True, help="Search query in Tamil (or transliteration).")
    parser.add_argument("--dataset", help="Path to a VerseRecord JSONL file.")
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--mode", choices=("hybrid", "bm25", "vector"), default="hybrid")
    parser.add_argument(
        "--model",
        default=None,
        help="Optional SentenceTransformer model name (defaults to offline CharNgramEmbedder).",
    )
    args = parser.parse_args(argv)

    if args.dataset:
        records = load_records_jsonl(args.dataset)
    else:
        records = (
            chunk_work_file("data/raw/aathichoodi_sample.txt", work_id="aathichoodi")
            + chunk_work_file("data/raw/thirukkural_sample.txt", work_id="thirukkural")
            + chunk_work_file("data/raw/naladiyar_sample.txt", work_id="naladiyar")
        )

    embedder: Embedder | None = (
        SentenceTransformerEmbedder(args.model) if args.model else None
    )
    retriever = HybridRetriever(records, embedder=embedder)
    results = retriever.search(args.query, top_k=args.top_k, mode=args.mode)

    for res in results:
        rec = res.record
        print(
            f"[{res.rank}] ({res.score:.4f}) {rec.work} #{rec.verse} "
            f"[{rec.section or '-'}]\n    {rec.text.replace(chr(10), ' / ')}\n"
            f"    Source: {rec.source}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
