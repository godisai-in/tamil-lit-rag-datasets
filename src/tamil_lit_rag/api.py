"""FastAPI service and basic web test screen for Tamil literature RAG datasets."""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, PlainTextResponse
from pydantic import BaseModel, Field

from tamil_lit_rag.chunker import ChunkMode, chunk_text
from tamil_lit_rag.retrieval import HybridRetriever, SearchMode
from tamil_lit_rag.schema import VerseRecord
from tamil_lit_rag.triples import generate_triples

STATIC_DIR = Path(__file__).resolve().parent / "static"


class TextIngestRequest(BaseModel):
    """Request payload for previewing or building a dataset from pasted Tamil text."""

    work: str = Field(..., min_length=1, examples=["Aathichoodi"])
    text: str = Field(..., min_length=1, description="Raw Tamil literary text.")
    source: str = Field(
        default="User-provided text",
        min_length=1,
        description="Source URL or citation.",
    )
    licence: str = Field(
        default="Public Domain",
        min_length=1,
        description="Reuse licence.",
    )
    mode: ChunkMode = Field(default="auto")
    lines_per_verse: int | None = Field(default=None, ge=1)


class PreviewResponse(BaseModel):
    work: str
    count: int
    records: list[VerseRecord]


class DatasetSummary(BaseModel):
    dataset_id: str
    work: str
    count: int


class DatasetBuildResponse(DatasetSummary):
    records: list[VerseRecord]


class QueryRequest(BaseModel):
    query: str = Field(..., min_length=1)
    top_k: int = Field(default=5, ge=1, le=50)
    mode: SearchMode = Field(default="hybrid")


class QueryHit(BaseModel):
    rank: int
    score: float
    bm25_rank: int | None = None
    vector_rank: int | None = None
    record: VerseRecord


class QueryResponse(BaseModel):
    dataset_id: str
    query: str
    mode: Literal["hybrid", "bm25", "vector"]
    results: list[QueryHit]


@dataclass
class _StoredDataset:
    dataset_id: str
    work: str
    records: list[VerseRecord]
    retriever: HybridRetriever


class DatasetStore:
    """In-memory store of built verse datasets and their hybrid retrievers."""

    def __init__(self) -> None:
        self._items: dict[str, _StoredDataset] = {}

    def create(self, work: str, records: list[VerseRecord]) -> _StoredDataset:
        dataset_id = uuid.uuid4().hex[:10]
        retriever = HybridRetriever(records)
        entry = _StoredDataset(
            dataset_id=dataset_id,
            work=work,
            records=records,
            retriever=retriever,
        )
        self._items[dataset_id] = entry
        return entry

    def get(self, dataset_id: str) -> _StoredDataset:
        if dataset_id not in self._items:
            raise HTTPException(status_code=404, detail=f"Dataset '{dataset_id}' not found")
        return self._items[dataset_id]

    def list_all(self) -> list[_StoredDataset]:
        return list(self._items.values())


def create_app() -> FastAPI:
    """Create and configure the FastAPI application."""
    app = FastAPI(
        title="Tamil Literature RAG Datasets",
        description="Paste Tamil literary texts, inspect verse chunks, build a hybrid RAG index, and export JSONL datasets.",
        version="0.1.0",
    )
    store = DatasetStore()

    @app.get("/", response_class=HTMLResponse)
    def home() -> HTMLResponse:
        index_file = STATIC_DIR / "index.html"
        return HTMLResponse(index_file.read_text(encoding="utf-8"))

    @app.get("/api/health")
    def health() -> dict[str, object]:
        return {"status": "ok", "datasets": len(store.list_all())}

    @app.post("/api/preview", response_model=PreviewResponse)
    def preview_chunks(payload: TextIngestRequest) -> PreviewResponse:
        try:
            records = chunk_text(
                payload.text,
                work=payload.work,
                source=payload.source,
                licence=payload.licence,
                mode=payload.mode,
                lines_per_verse=payload.lines_per_verse,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return PreviewResponse(work=payload.work, count=len(records), records=records)

    @app.post("/api/datasets", response_model=DatasetBuildResponse)
    def build_dataset(payload: TextIngestRequest) -> DatasetBuildResponse:
        try:
            records = chunk_text(
                payload.text,
                work=payload.work,
                source=payload.source,
                licence=payload.licence,
                mode=payload.mode,
                lines_per_verse=payload.lines_per_verse,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        if not records:
            raise HTTPException(
                status_code=422,
                detail="No verses could be extracted from the provided text.",
            )

        stored = store.create(payload.work, records)
        return DatasetBuildResponse(
            dataset_id=stored.dataset_id,
            work=stored.work,
            count=len(stored.records),
            records=stored.records,
        )

    @app.get("/api/datasets", response_model=list[DatasetSummary])
    def list_datasets() -> list[DatasetSummary]:
        return [
            DatasetSummary(dataset_id=d.dataset_id, work=d.work, count=len(d.records))
            for d in store.list_all()
        ]

    @app.post("/api/datasets/{dataset_id}/query", response_model=QueryResponse)
    def query_dataset(dataset_id: str, payload: QueryRequest) -> QueryResponse:
        stored = store.get(dataset_id)
        hits = stored.retriever.search(
            payload.query,
            top_k=payload.top_k,
            mode=payload.mode,
        )
        return QueryResponse(
            dataset_id=dataset_id,
            query=payload.query,
            mode=payload.mode,
            results=[
                QueryHit(
                    rank=h.rank,
                    score=h.score,
                    bm25_rank=h.bm25_rank,
                    vector_rank=h.vector_rank,
                    record=h.record,
                )
                for h in hits
            ],
        )

    @app.get("/api/datasets/{dataset_id}/export")
    def export_dataset(dataset_id: str) -> PlainTextResponse:
        stored = store.get(dataset_id)
        lines = [
            json.dumps(rec.model_dump(), ensure_ascii=False)
            for rec in stored.records
        ]
        safe_name = "".join(
            ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in stored.work.lower()
        ).strip("_") or "dataset"
        return PlainTextResponse(
            content="\n".join(lines) + "\n",
            media_type="application/x-ndjson; charset=utf-8",
            headers={
                "Content-Disposition": f'attachment; filename="{safe_name}_{dataset_id}.jsonl"'
            },
        )

    @app.get("/api/datasets/{dataset_id}/export-triples")
    def export_training_triples(dataset_id: str, num_negatives: int = 2) -> PlainTextResponse:
        stored = store.get(dataset_id)
        if len(stored.records) < 2:
            raise HTTPException(
                status_code=422,
                detail="At least 2 verses are required to generate training triples with hard negatives.",
            )
        triples = generate_triples(stored.records, num_negatives=max(1, min(num_negatives, 5)))
        lines = [json.dumps(t.model_dump(), ensure_ascii=False) for t in triples]
        safe_name = "".join(
            ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in stored.work.lower()
        ).strip("_") or "dataset"
        return PlainTextResponse(
            content="\n".join(lines) + "\n",
            media_type="application/x-ndjson; charset=utf-8",
            headers={
                "Content-Disposition": f'attachment; filename="{safe_name}_{dataset_id}_triples.jsonl"'
            },
        )

    return app


app = create_app()
