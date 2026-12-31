"""Data schemas aligned with the GoDisai / Kaniyam tamil-lit-rag-datasets spec."""

from typing import List, Optional, Literal
from pydantic import BaseModel, Field


class VerseRecord(BaseModel):
    """Atomic retrieval unit: a single verse with literary metadata."""

    id: str = Field(..., description="Unique verse identifier, e.g. 'aathichoodi:uyir-varukkam:1'")
    work: str = Field(..., description="Title of the literary work, e.g. 'Aathichoodi'")
    section: str = Field(default="general", description="Chapter, athigaram, or varukkam name")
    verse: int = Field(..., ge=1, description="1-based verse number within the section or work")
    text: str = Field(..., min_length=1, description="NFC-normalized original verse text")
    commentary: Optional[str] = Field(
        default=None, description="Optional meaning, porul, or commentary text"
    )
    source: str = Field(default="user-input", description="Where the source text came from")
    licence: str = Field(default="Public Domain", description="Reuse licence of the source text")


class TrainingTriple(BaseModel):
    """Query / positive / hard-negative record for embedding model fine-tuning."""

    id: str = Field(..., description="Unique triple identifier")
    query: str = Field(..., description="Question or search prompt targeting the positive verse")
    positive_id: str = Field(..., description="VerseRecord.id of the ground-truth answer")
    positive_text: str = Field(..., description="Text of the positive verse")
    hard_negative_ids: List[str] = Field(
        default_factory=list, description="IDs of lexically similar non-matching verses"
    )
    hard_negative_texts: List[str] = Field(
        default_factory=list, description="Texts of the hard-negative verses"
    )
    work: str
    section: str
    source: str = "auto-generated"
    generation_method: str = "template+bm25-hard-negative"


class ManualEvalQuery(BaseModel):
    """Hand-written evaluation query matched by (work, verse) so it stays resilient to slug changes."""

    id: str
    work: str
    verse: int = Field(..., ge=1)
    query: str = Field(..., min_length=1)
    style: str = Field(default="modern-tamil")
    note: Optional[str] = None


class ManualQueryOutcome(BaseModel):
    """Per-query result from the hand-written benchmark (using Hybrid RRF rank)."""

    id: str
    query: str
    style: str
    expected_work: str
    expected_verse: int
    hybrid_rank: Optional[int] = None
    bm25_rank: Optional[int] = None
    vector_rank: Optional[int] = None
    top_hit_verse: Optional[int] = None
    top_hit_text: Optional[str] = None


class ChunkPreviewRequest(BaseModel):
    raw_text: str = Field(..., min_length=1)
    work: str = Field(default="Aathichoodi")
    source: str = Field(default="user-input")
    licence: str = Field(default="Public Domain")


class BuildDatasetRequest(BaseModel):
    raw_text: str = Field(..., min_length=1)
    work: str = Field(default="Aathichoodi")
    source: str = Field(default="user-input")
    licence: str = Field(default="Public Domain")
    num_hard_negatives: int = Field(default=3, ge=1, le=10)
    questions_per_verse: int = Field(default=2, ge=1, le=5)


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1)
    top_k: int = Field(default=5, ge=1, le=20)
    mode: Literal["hybrid", "bm25", "vector"] = Field(default="hybrid")
    rrf_k: int = Field(default=60, ge=1, le=200)


class SearchResult(BaseModel):
    rank: int
    record: VerseRecord
    score: float
    bm25_score: float = 0.0
    vector_score: float = 0.0
    bm25_rank: Optional[int] = None
    vector_rank: Optional[int] = None


class EvalModeMetrics(BaseModel):
    mode: str
    num_queries: int
    recall_at_1: float
    recall_at_3: float
    recall_at_5: float
    recall_at_10: float
    mrr: float


class DatasetStats(BaseModel):
    work: str
    num_verses: int
    num_sections: int
    num_triples: int
    manual_queries_matched: int = 0
    vector_backend: str
    sections: List[str]
    verses_path: str
    triples_path: str
    eval_report_path: str
