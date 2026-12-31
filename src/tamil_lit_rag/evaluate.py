"""Retrieval evaluation harness computing Recall@K and MRR."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

from pydantic import BaseModel, ConfigDict, Field

from tamil_lit_rag.chunker import chunk_work_file
from tamil_lit_rag.retrieval import (
    Embedder,
    HybridRetriever,
    SearchMode,
    SentenceTransformerEmbedder,
)
from tamil_lit_rag.schema import VerseRecord, load_records_jsonl


class EvalQuestion(BaseModel):
    """A hand-crafted evaluation question with ground-truth verse IDs."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    id: str = Field(..., min_length=1)
    query: str = Field(..., min_length=1)
    relevant_ids: list[str] = Field(..., min_length=1)
    work: str | None = None
    query_type: str | None = None


@dataclass(frozen=True)
class QuestionOutcome:
    """Per-question evaluation result for error analysis."""

    question_id: str
    query: str
    relevant_ids: list[str]
    retrieved_ids: list[str]
    reciprocal_rank: float
    recall_at_k: dict[int, float]


@dataclass(frozen=True)
class EvalSummary:
    """Aggregated retrieval metrics for a single retriever configuration."""

    mode: str
    num_questions: int
    mrr: float
    recall_at_k: dict[int, float]
    outcomes: list[QuestionOutcome]


def load_eval_questions(path: str | Path) -> list[EvalQuestion]:
    """Load and validate evaluation questions from a UTF-8 JSONL file."""
    questions: list[EvalQuestion] = []
    file_path = Path(path)
    with file_path.open("r", encoding="utf-8") as handle:
        for line_num, raw_line in enumerate(handle, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                questions.append(EvalQuestion.model_validate(json.loads(stripped)))
            except Exception as exc:
                raise ValueError(
                    f"Invalid eval question at {file_path}:{line_num}: {exc}"
                ) from exc
    return questions


def recall_at_k(retrieved_ids: Sequence[str], relevant_ids: Sequence[str], k: int) -> float:
    """Compute Recall@K: fraction of relevant IDs retrieved within the top K results."""
    if k <= 0 or not relevant_ids:
        return 0.0
    relevant_set = set(relevant_ids)
    top_k_set = set(retrieved_ids[:k])
    return len(top_k_set & relevant_set) / len(relevant_set)


def reciprocal_rank(retrieved_ids: Sequence[str], relevant_ids: Sequence[str]) -> float:
    """Compute Reciprocal Rank (1/rank of first relevant result, or 0.0 if absent)."""
    relevant_set = set(relevant_ids)
    for rank, doc_id in enumerate(retrieved_ids, start=1):
        if doc_id in relevant_set:
            return 1.0 / rank
    return 0.0


def evaluate_retriever(
    retriever: HybridRetriever,
    questions: Sequence[EvalQuestion],
    *,
    ks: Sequence[int] = (1, 3, 5),
    mode: SearchMode = "hybrid",
) -> EvalSummary:
    """Evaluate a retriever over *questions* and report Recall@K and MRR."""
    sorted_ks = sorted({k for k in ks if k > 0})
    if not sorted_ks:
        raise ValueError("ks must contain at least one positive integer")
    max_k = max(sorted_ks)

    outcomes: list[QuestionOutcome] = []
    rr_sum = 0.0
    recall_sums: dict[int, float] = {k: 0.0 for k in sorted_ks}

    for q in questions:
        results = retriever.search(q.query, top_k=max_k, mode=mode)
        retrieved_ids = [res.record.id or "" for res in results]
        rr = reciprocal_rank(retrieved_ids, q.relevant_ids)
        recalls = {k: recall_at_k(retrieved_ids, q.relevant_ids, k) for k in sorted_ks}

        rr_sum += rr
        for k, val in recalls.items():
            recall_sums[k] += val

        outcomes.append(
            QuestionOutcome(
                question_id=q.id,
                query=q.query,
                relevant_ids=list(q.relevant_ids),
                retrieved_ids=retrieved_ids,
                reciprocal_rank=rr,
                recall_at_k=recalls,
            )
        )

    n = len(questions)
    return EvalSummary(
        mode=mode,
        num_questions=n,
        mrr=(rr_sum / n) if n else 0.0,
        recall_at_k={k: (recall_sums[k] / n) if n else 0.0 for k in sorted_ks},
        outcomes=outcomes,
    )


def compare_modes(
    retriever: HybridRetriever,
    questions: Sequence[EvalQuestion],
    *,
    ks: Sequence[int] = (1, 3, 5),
    modes: Sequence[SearchMode] = ("bm25", "vector", "hybrid"),
) -> list[EvalSummary]:
    """Run evaluation across multiple retrieval modes on the same question set."""
    return [evaluate_retriever(retriever, questions, ks=ks, mode=m) for m in modes]


def format_markdown_report(
    summaries: Sequence[EvalSummary],
    *,
    title: str = "Retrieval Evaluation Report",
    embedder_label: str = "CharNgramEmbedder (offline baseline)",
    corpus_size: int | None = None,
) -> str:
    """Format one or more EvalSummary results as a Markdown comparison table."""
    if not summaries:
        return f"# {title}\n\nNo evaluation results.\n"

    ks = sorted(summaries[0].recall_at_k.keys())
    header_cols = ["Mode", "Questions", "MRR"] + [f"Recall@{k}" for k in ks]
    lines = [
        f"# {title}",
        "",
        f"- **Embedder**: `{embedder_label}`",
    ]
    if corpus_size is not None:
        lines.append(f"- **Indexed verses**: {corpus_size}")
    lines.extend(
        [
            f"- **Evaluation questions**: {summaries[0].num_questions}",
            "",
            "| " + " | ".join(header_cols) + " |",
            "| " + " | ".join(["---"] + ["---:"] * (len(header_cols) - 1)) + " |",
        ]
    )

    for summary in summaries:
        row = [
            f"`{summary.mode}`",
            str(summary.num_questions),
            f"{summary.mrr:.4f}",
        ] + [f"{summary.recall_at_k[k]:.4f}" for k in ks]
        lines.append("| " + " | ".join(row) + " |")

    lines.append("")
    return "\n".join(lines)


def _load_default_corpus() -> list[VerseRecord]:
    return (
        chunk_work_file("data/raw/aathichoodi_sample.txt", work_id="aathichoodi")
        + chunk_work_file("data/raw/thirukkural_sample.txt", work_id="thirukkural")
        + chunk_work_file("data/raw/naladiyar_sample.txt", work_id="naladiyar")
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate BM25, vector, and hybrid retrieval with Recall@K and MRR."
    )
    parser.add_argument("--questions", default="eval/questions.jsonl")
    parser.add_argument("--dataset", default=None, help="Optional VerseRecord JSONL dataset.")
    parser.add_argument("--ks", type=int, nargs="+", default=[1, 3, 5])
    parser.add_argument(
        "--model",
        default=None,
        help="Optional SentenceTransformer model name (defaults to offline CharNgramEmbedder).",
    )
    parser.add_argument("--output-md", default=None, help="Optional path to save Markdown report.")
    parser.add_argument("--output-json", default=None, help="Optional path to save JSON metrics.")
    args = parser.parse_args(argv)

    records = load_records_jsonl(args.dataset) if args.dataset else _load_default_corpus()
    questions = load_eval_questions(args.questions)
    embedder: Embedder | None = SentenceTransformerEmbedder(args.model) if args.model else None
    embedder_label = args.model or "CharNgramEmbedder (offline baseline)"

    retriever = HybridRetriever(records, embedder=embedder)
    summaries = compare_modes(retriever, questions, ks=args.ks)
    report_md = format_markdown_report(
        summaries,
        embedder_label=embedder_label,
        corpus_size=len(records),
    )

    print(report_md)

    if args.output_md:
        out_md = Path(args.output_md)
        out_md.parent.mkdir(parents=True, exist_ok=True)
        out_md.write_text(report_md, encoding="utf-8")

    if args.output_json:
        out_json = Path(args.output_json)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        payload = [asdict(s) for s in summaries]
        out_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
