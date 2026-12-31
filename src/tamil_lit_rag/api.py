"""FastAPI service for the Tamil Literature RAG Dataset Generation Pipeline."""

from pathlib import Path
from typing import Dict, List

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles

from .chunker import chunk_literature
from .dataset_builder import generate_training_triples, save_jsonl
from .evaluator import (
    evaluate_all_modes,
    evaluate_manual_suite,
    load_manual_queries,
    save_eval_report,
)
from .retriever import HybridRetriever
from .schema import (
    BuildDatasetRequest,
    ChunkPreviewRequest,
    DatasetStats,
    EvalModeMetrics,
    ManualQueryOutcome,
    SearchRequest,
    SearchResult,
    TrainingTriple,
    VerseRecord,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
EVAL_DIR = DATA_DIR / "eval"
PROCESSED_DIR = DATA_DIR / "processed"
STATIC_DIR = PROJECT_ROOT / "static"

MANUAL_QUERIES_JSONL = EVAL_DIR / "manual_queries.jsonl"
VERSES_JSONL = PROCESSED_DIR / "verses.jsonl"
TRIPLES_JSONL = PROCESSED_DIR / "training_triples.jsonl"
EVAL_JSON = PROCESSED_DIR / "eval_report.json"
EVAL_MD = PROCESSED_DIR / "eval_report.md"

ALLOWED_UPLOAD_EXTENSIONS = {".txt", ".md"}
MAX_UPLOAD_BYTES = 5 * 1024 * 1024  # 5 MB

SAMPLE_REGISTRY: Dict[str, dict] = {
    "aathichoodi": {
        "id": "aathichoodi",
        "work": "Aathichoodi",
        "source": "Avvaiyar — tk120404/Aathichudi (Public Domain)",
        "licence": "Public Domain",
        "full_filename": "aathichoodi_full.txt",
        "filename": "aathichoodi_sample.txt",
    },
    "thirukkural": {
        "id": "thirukkural",
        "work": "Thirukkural",
        "source": "Thiruvalluvar — tk120404/thirukkural (Apache-2.0 / Public Domain)",
        "licence": "Public Domain",
        "full_filename": "thirukkural_full.txt",
        "filename": "thirukkural_sample.txt",
    },
    "naladiyar": {
        "id": "naladiyar",
        "work": "Naladiyar",
        "source": "Samana Munivargal — Project Madurai pmuni0016 (Public Domain)",
        "licence": "Public Domain",
        "full_filename": "naladiyar_full.txt",
        "filename": "naladiyar_sample.txt",
    },
}


def _resolve_work_file(meta: dict) -> tuple[Path, bool]:
    """Prefer the full corpus file (*_full.txt) if downloaded, otherwise fall back to *_sample.txt."""
    full_path = RAW_DIR / meta["full_filename"]
    if full_path.exists() and full_path.stat().st_size > 200:
        return full_path, True
    return RAW_DIR / meta["filename"], False


app = FastAPI(
    title="Tamil Literature RAG Dataset Generator",
    description=(
        "Turn Tamil literary texts into structured verse records and embedding fine-tuning "
        "triples, then test retrieval quality with BM25 + Vector + Reciprocal Rank Fusion."
    ),
    version="0.3.1",
)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


class PipelineState:
    """In-memory state holding the currently built dataset, retriever, and evaluation metrics."""

    def __init__(self) -> None:
        self.retriever = HybridRetriever()
        self.verses: List[VerseRecord] = []
        self.triples: List[TrainingTriple] = []
        self.metrics: Dict[str, EvalModeMetrics] = {}
        self.manual_metrics: Dict[str, EvalModeMetrics] = {}
        self.manual_outcomes: List[ManualQueryOutcome] = []
        self.work_name: str = ""


state = PipelineState()


@app.get("/", response_class=HTMLResponse)
def serve_ui() -> HTMLResponse:
    index_file = STATIC_DIR / "index.html"
    if not index_file.exists():
        return HTMLResponse("<h1>UI not found</h1><p>Check static/index.html</p>", status_code=404)
    return HTMLResponse(index_file.read_text(encoding="utf-8"))


@app.get("/api/health")
def health() -> dict:
    return {
        "status": "ok",
        "work_loaded": state.work_name or None,
        "num_verses": len(state.verses),
        "num_triples": len(state.triples),
        "manual_queries_matched": len(state.manual_outcomes),
        "vector_backend": state.retriever.vector_backend,
        "available_samples": list(SAMPLE_REGISTRY.keys()),
    }


@app.get("/api/samples")
def list_samples() -> List[dict]:
    """List all built-in Tamil literature works, indicating whether full or sample is available."""
    items: List[dict] = []
    for meta in SAMPLE_REGISTRY.values():
        path, is_full = _resolve_work_file(meta)
        if path.exists():
            items.append({**meta, "active_file": path.name, "is_full": is_full})
    return items


@app.get("/api/sample/{sample_id}")
def get_sample_by_id(sample_id: str) -> dict:
    meta = SAMPLE_REGISTRY.get(sample_id.lower())
    if not meta:
        raise HTTPException(
            status_code=404,
            detail=f"Unknown sample '{sample_id}'. Available: {', '.join(SAMPLE_REGISTRY.keys())}",
        )
    path, is_full = _resolve_work_file(meta)
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"Work file '{path.name}' not found.")
    return {
        "id": meta["id"],
        "work": meta["work"],
        "source": meta["source"] if is_full else f"{meta['work']} (Sample)",
        "licence": meta["licence"],
        "is_full": is_full,
        "active_file": path.name,
        "raw_text": path.read_text(encoding="utf-8"),
    }


@app.get("/api/sample")
def get_default_sample() -> dict:
    """Backward-compatible endpoint returning Aathichoodi."""
    return get_sample_by_id("aathichoodi")


@app.post("/api/upload-text")
async def upload_text_file(file: UploadFile = File(...)) -> dict:
    """Accept a UTF-8 .txt or .md Tamil literature file and return its text + suggested metadata."""
    filename = file.filename or "uploaded_text.txt"
    ext = Path(filename).suffix.lower()
    if ext not in ALLOWED_UPLOAD_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{ext}'. Please upload a .txt or .md file.",
        )

    raw_bytes = await file.read()
    if len(raw_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=400,
            detail="File is too large. Maximum supported size is 5 MB.",
        )
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded file is empty.")

    try:
        text = raw_bytes.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise HTTPException(
            status_code=400,
            detail="File must be UTF-8 encoded so Tamil characters are preserved accurately.",
        ) from exc

    suggested_work = Path(filename).stem.replace("_", " ").replace("-", " ").strip().title()
    return {
        "filename": filename,
        "size_bytes": len(raw_bytes),
        "work": suggested_work or "Untitled Work",
        "source": f"Uploaded file ({filename})",
        "licence": "Public Domain",
        "raw_text": text,
    }


@app.post("/api/preview-chunks", response_model=List[VerseRecord])
def preview_chunks(req: ChunkPreviewRequest) -> List[VerseRecord]:
    records = chunk_literature(
        raw_text=req.raw_text,
        work=req.work,
        source=req.source,
        licence=req.licence,
    )
    if not records:
        raise HTTPException(status_code=400, detail="No verses could be extracted from the input.")
    return records


@app.post("/api/build-dataset", response_model=DatasetStats)
def build_dataset(req: BuildDatasetRequest) -> DatasetStats:
    records = chunk_literature(
        raw_text=req.raw_text,
        work=req.work,
        source=req.source,
        licence=req.licence,
    )
    if not records:
        raise HTTPException(status_code=400, detail="No verses could be extracted from the input.")

    triples = generate_training_triples(
        records=records,
        num_hard_negatives=req.num_hard_negatives,
        questions_per_verse=req.questions_per_verse,
    )

    state.work_name = req.work
    state.verses = records
    state.triples = triples
    state.retriever.index(records)
    state.metrics = evaluate_all_modes(state.retriever, triples)

    manual_queries = load_manual_queries(MANUAL_QUERIES_JSONL)
    state.manual_metrics, state.manual_outcomes = evaluate_manual_suite(
        state.retriever, manual_queries
    )

    save_jsonl(records, VERSES_JSONL)
    save_jsonl(triples, TRIPLES_JSONL)
    save_eval_report(
        metrics_by_mode=state.metrics,
        vector_backend=state.retriever.vector_backend,
        json_path=EVAL_JSON,
        md_path=EVAL_MD,
        manual_metrics=state.manual_metrics,
        manual_outcomes=state.manual_outcomes,
    )

    sections = list(dict.fromkeys(r.section for r in records))
    return DatasetStats(
        work=req.work,
        num_verses=len(records),
        num_sections=len(sections),
        num_triples=len(triples),
        manual_queries_matched=len(state.manual_outcomes),
        vector_backend=state.retriever.vector_backend,
        sections=sections,
        verses_path=str(VERSES_JSONL.relative_to(PROJECT_ROOT)),
        triples_path=str(TRIPLES_JSONL.relative_to(PROJECT_ROOT)),
        eval_report_path=str(EVAL_MD.relative_to(PROJECT_ROOT)),
    )


@app.post("/api/search", response_model=List[SearchResult])
def search_verses(req: SearchRequest) -> List[SearchResult]:
    if not state.verses:
        raise HTTPException(
            status_code=400,
            detail="No dataset indexed yet. Call /api/build-dataset first.",
        )
    return state.retriever.search(
        query=req.query,
        top_k=req.top_k,
        mode=req.mode,
        rrf_k=req.rrf_k,
    )


@app.get("/api/evaluate")
def get_evaluation() -> dict:
    if not state.metrics:
        raise HTTPException(
            status_code=400,
            detail="No evaluation report yet. Build a dataset first.",
        )
    return {
        "work": state.work_name,
        "vector_backend": state.retriever.vector_backend,
        "modes": {k: v.model_dump() for k, v in state.metrics.items()},
        "manual_modes": {k: v.model_dump() for k, v in state.manual_metrics.items()},
        "manual_queries_matched": len(state.manual_outcomes),
    }


@app.get("/api/evaluate/manual")
def get_manual_evaluation() -> dict:
    """Return hand-written benchmark metrics and per-query pass/miss rank breakdown."""
    if not state.verses:
        raise HTTPException(
            status_code=400,
            detail="No dataset indexed yet. Build a dataset first.",
        )
    return {
        "work": state.work_name,
        "vector_backend": state.retriever.vector_backend,
        "matched_queries": len(state.manual_outcomes),
        "modes": {k: v.model_dump() for k, v in state.manual_metrics.items()},
        "outcomes": [o.model_dump() for o in state.manual_outcomes],
    }


@app.get("/api/export/verses")
def export_verses() -> FileResponse:
    if not VERSES_JSONL.exists():
        raise HTTPException(status_code=404, detail="verses.jsonl not generated yet.")
    return FileResponse(
        path=str(VERSES_JSONL),
        media_type="application/jsonl",
        filename="verses.jsonl",
    )


@app.get("/api/export/triples")
def export_triples() -> FileResponse:
    if not TRIPLES_JSONL.exists():
        raise HTTPException(status_code=404, detail="training_triples.jsonl not generated yet.")
    return FileResponse(
        path=str(TRIPLES_JSONL),
        media_type="application/jsonl",
        filename="training_triples.jsonl",
    )
