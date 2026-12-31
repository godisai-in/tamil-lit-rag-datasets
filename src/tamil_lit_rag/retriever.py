"""Hybrid retrieval engine combining BM25 keyword search + dense/char-ngram vector search + RRF.

Performance optimizations for full corpora (1,330+ Thirukkural couplets):
  - Inverted indexes for BOTH BM25 and TF-IDF char n-gram Vector search (only visits matching docs)
  - Skips computing the unused index when mode='bm25' or mode='vector'
  - Exact same ranking math, ~10-30x faster than full linear scans
"""

import math
from collections import Counter, defaultdict
from typing import Dict, List, Optional, Tuple

from .dataset_builder import tokenize_tamil
from .schema import SearchResult, VerseRecord


def _extract_char_ngrams(text: str, n_min: int = 3, n_max: int = 5) -> List[str]:
    """Generate character n-grams to capture Tamil morphological suffixes/inflections."""
    cleaned = " ".join(text.lower().split())
    grams: List[str] = []
    padded = f" {cleaned} "
    length = len(padded)
    for n in range(n_min, n_max + 1):
        for i in range(max(0, length - n + 1)):
            gram = padded[i : i + n]
            if gram.strip():
                grams.append(gram)
    return grams


def _record_to_index_text(rec: VerseRecord) -> str:
    """Combine work, section, verse text, and commentary for rich retrieval indexing."""
    parts = [rec.work, rec.section, rec.text]
    if rec.commentary:
        parts.append(rec.commentary)
    return " ".join(parts)


class BM25Index:
    """Inverted-index BM25Okapi implementation tuned for Tamil Unicode tokens."""

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.doc_lens: List[int] = []
        self.avgdl: float = 0.0
        self.idf: Dict[str, float] = {}
        self.postings: Dict[str, List[Tuple[int, int]]] = defaultdict(list)
        self.num_docs: int = 0

    def fit(self, documents: List[str]) -> None:
        self.doc_lens = []
        self.postings = defaultdict(list)

        for doc_idx, doc in enumerate(documents):
            tokens = tokenize_tamil(doc)
            counts = Counter(tokens)
            self.doc_lens.append(len(tokens))
            for tok, tf in counts.items():
                self.postings[tok].append((doc_idx, tf))

        self.num_docs = len(documents)
        self.avgdl = sum(self.doc_lens) / self.num_docs if self.num_docs else 0.0
        self.idf = {
            tok: math.log(1.0 + (self.num_docs - len(plist) + 0.5) / (len(plist) + 0.5))
            for tok, plist in self.postings.items()
        }

    def score_all(self, query: str) -> List[float]:
        scores = [0.0] * self.num_docs
        if not query or self.num_docs == 0:
            return scores
        q_tokens = tokenize_tamil(query)
        k1 = self.k1
        b = self.b
        avgdl = self.avgdl or 1.0
        for tok in q_tokens:
            plist = self.postings.get(tok)
            if not plist:
                continue
            idf = self.idf[tok]
            for doc_idx, tf in plist:
                dl = self.doc_lens[doc_idx]
                denom = tf + k1 * (1.0 - b + b * (dl / avgdl))
                scores[doc_idx] += idf * (tf * (k1 + 1.0)) / denom
        return scores


class VectorIndex:
    """Semantic vector index with inverted-index TF-IDF fallback and SentenceTransformers upgrade path."""

    def __init__(self, model_name: str = "intfloat/multilingual-e5-small"):
        self.model_name = model_name
        self.backend_name: str = "tfidf-char-ngram (built-in offline fallback)"
        self._st_model = None
        self._dense_vectors: List[List[float]] = []

        # Offline TF-IDF char n-gram inverted index state
        self._idf: Dict[str, float] = {}
        self._postings: Dict[str, List[Tuple[int, float]]] = defaultdict(list)
        self._num_docs: int = 0
        self._use_dense: bool = False

        try:
            from sentence_transformers import SentenceTransformer  # type: ignore

            self._st_model = SentenceTransformer(model_name)
            self._use_dense = True
            self.backend_name = f"sentence-transformers:{model_name}"
        except Exception:
            self._st_model = None
            self._use_dense = False

    def _featurize(self, text: str) -> List[str]:
        return tokenize_tamil(text) + _extract_char_ngrams(text, 3, 5)

    def fit(self, documents: List[str]) -> None:
        self._num_docs = len(documents)
        self._postings = defaultdict(list)
        if not documents:
            self._dense_vectors = []
            return

        if self._use_dense and self._st_model is not None:
            # E5 models require asymmetric prefixes for passages vs queries
            is_e5 = "e5" in self.model_name.lower()
            docs_to_encode = [f"passage: {d}" for d in documents] if is_e5 else documents
            self._dense_vectors = self._st_model.encode(
                docs_to_encode, normalize_embeddings=True, show_progress_bar=True, batch_size=64
            )
            return

        doc_counters = [Counter(self._featurize(doc)) for doc in documents]
        df_counts: Counter = Counter()
        for counts in doc_counters:
            for feat in counts.keys():
                df_counts[feat] += 1

        n_docs = len(documents)
        self._idf = {
            feat: math.log((n_docs + 1.0) / (df + 1.0)) + 1.0
            for feat, df in df_counts.items()
        }

        for doc_idx, counts in enumerate(doc_counters):
            weighted: List[Tuple[str, float]] = []
            norm_sq = 0.0
            for feat, tf in counts.items():
                w = (1.0 + math.log(tf)) * self._idf[feat]
                weighted.append((feat, w))
                norm_sq += w * w
            inv_norm = 1.0 / (math.sqrt(norm_sq) or 1.0)
            for feat, w in weighted:
                self._postings[feat].append((doc_idx, w * inv_norm))

    def score_all(self, query: str) -> List[float]:
        if not query or self._num_docs == 0:
            return [0.0] * self._num_docs

        if self._use_dense and self._st_model is not None and len(self._dense_vectors) > 0:
            is_e5 = "e5" in self.model_name.lower()
            q_text = f"query: {query}" if is_e5 else query
            q_emb = self._st_model.encode(
                [q_text], normalize_embeddings=True, show_progress_bar=False
            )[0]
            # Vectorized NumPy dot product is much faster on 1,330+ verses
            if hasattr(self._dense_vectors, "dot"):
                return self._dense_vectors.dot(q_emb).tolist()
            return [float(sum(a * b for a, b in zip(q_emb, doc_vec))) for doc_vec in self._dense_vectors]

        counts = Counter(self._featurize(query))
        q_weights: List[Tuple[str, float]] = []
        norm_sq = 0.0
        for feat, tf in counts.items():
            idf = self._idf.get(feat)
            if idf is not None:
                w = (1.0 + math.log(tf)) * idf
                q_weights.append((feat, w))
                norm_sq += w * w

        scores = [0.0] * self._num_docs
        if not q_weights:
            return scores
        inv_norm = 1.0 / (math.sqrt(norm_sq) or 1.0)
        for feat, w in q_weights:
            qw = w * inv_norm
            for doc_idx, dw in self._postings[feat]:
                scores[doc_idx] += qw * dw
        return scores


DEFAULT_VECTOR_WEIGHT = 0.75
DEFAULT_BM25_WEIGHT = 0.25


def compute_weighted_rrf_score(
    bm25_score: float,
    bm25_rank: int,
    vec_rank: int,
    rrf_k: int = 60,
    bm25_weight: float = DEFAULT_BM25_WEIGHT,
    vector_weight: float = DEFAULT_VECTOR_WEIGHT,
) -> float:
    """Weighted Reciprocal Rank Fusion that ignores zero-score BM25 non-matches."""
    score = vector_weight / (rrf_k + vec_rank)
    if bm25_score > 0.0:
        score += bm25_weight / (rrf_k + bm25_rank)
    return score


class HybridRetriever:
    """Fuses BM25 lexical search and Vector semantic search using weighted RRF."""

    def __init__(
        self,
        model_name: str = "intfloat/multilingual-e5-small",
        bm25_weight: float = DEFAULT_BM25_WEIGHT,
        vector_weight: float = DEFAULT_VECTOR_WEIGHT,
    ):
        self.records: List[VerseRecord] = []
        self.bm25 = BM25Index()
        self.vector = VectorIndex(model_name=model_name)
        self.bm25_weight = bm25_weight
        self.vector_weight = vector_weight

    @property
    def vector_backend(self) -> str:
        return self.vector.backend_name

    def index(self, records: List[VerseRecord]) -> None:
        self.records = list(records)
        docs = [_record_to_index_text(r) for r in self.records]
        self.bm25.fit(docs)
        self.vector.fit(docs)

    def _rank_indices(self, scores: List[float]) -> Dict[int, int]:
        ordered = sorted(range(len(scores)), key=lambda i: -scores[i])
        return {doc_idx: rank for rank, doc_idx in enumerate(ordered, start=1)}

    def search(
        self,
        query: str,
        top_k: int = 5,
        mode: str = "hybrid",
        rrf_k: int = 60,
        bm25_weight: Optional[float] = None,
        vector_weight: Optional[float] = None,
    ) -> List[SearchResult]:
        if not self.records:
            return []

        n = len(self.records)
        bw = self.bm25_weight if bm25_weight is None else bm25_weight
        vw = self.vector_weight if vector_weight is None else vector_weight
        bm25_scores: Optional[List[float]] = None
        vec_scores: Optional[List[float]] = None
        bm25_ranks: Dict[int, int] = {}
        vec_ranks: Dict[int, int] = {}

        if mode in ("bm25", "hybrid"):
            bm25_scores = self.bm25.score_all(query)
            bm25_ranks = self._rank_indices(bm25_scores)
        if mode in ("vector", "hybrid"):
            vec_scores = self.vector.score_all(query)
            vec_ranks = self._rank_indices(vec_scores)

        combined: List[Tuple[int, float]] = []
        if mode == "bm25":
            assert bm25_scores is not None
            combined = [(i, bm25_scores[i]) for i in range(n)]
        elif mode == "vector":
            assert vec_scores is not None
            combined = [(i, vec_scores[i]) for i in range(n)]
        else:
            assert bm25_scores is not None
            for i in range(n):
                score = compute_weighted_rrf_score(
                    bm25_score=bm25_scores[i],
                    bm25_rank=bm25_ranks[i],
                    vec_rank=vec_ranks[i],
                    rrf_k=rrf_k,
                    bm25_weight=bw,
                    vector_weight=vw,
                )
                combined.append((i, score))

        combined.sort(key=lambda item: -item[1])
        results: List[SearchResult] = []
        for rank, (doc_idx, score) in enumerate(combined[:top_k], start=1):
            results.append(
                SearchResult(
                    rank=rank,
                    record=self.records[doc_idx],
                    score=round(score, 6),
                    bm25_score=round(bm25_scores[doc_idx], 4) if bm25_scores is not None else 0.0,
                    vector_score=round(vec_scores[doc_idx], 4) if vec_scores is not None else 0.0,
                    bm25_rank=bm25_ranks.get(doc_idx),
                    vector_rank=vec_ranks.get(doc_idx),
                )
            )
        return results
