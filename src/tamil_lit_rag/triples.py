"""Generate (query, positive, hard_negatives) training triples for embedding fine-tuning."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Callable, Iterable, Sequence

from pydantic import BaseModel, ConfigDict, Field, model_validator

from tamil_lit_rag.chunker import chunk_work_file
from tamil_lit_rag.normalize import normalize_line
from tamil_lit_rag.retrieval import HybridRetriever, tokenize_tamil
from tamil_lit_rag.schema import VerseRecord, load_records_jsonl

_WORK_TAMIL_NAMES: dict[str, str] = {
    "Aathichoodi": "ஆத்திசூடி",
    "Thirukkural": "திருக்குறள்",
    "Naladiyar": "நாலடியார்",
}


class TrainingTriple(BaseModel):
    """A single contrastive training example for embedding fine-tuning."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    id: str = Field(..., min_length=1)
    query: str = Field(..., min_length=1)
    positive: str = Field(..., min_length=1)
    hard_negatives: list[str] = Field(..., min_length=1)
    positive_id: str = Field(..., min_length=1)
    hard_negative_ids: list[str] = Field(..., min_length=1)
    work: str = Field(..., min_length=1)
    section: str | None = None
    strategy: str = Field(default="hybrid_and_same_section")
    hand_checked: bool = Field(default=False)

    @model_validator(mode="after")
    def _validate_no_leakage(self) -> TrainingTriple:
        if len(self.hard_negatives) != len(self.hard_negative_ids):
            raise ValueError("hard_negatives and hard_negative_ids must have the same length")
        if self.positive_id in self.hard_negative_ids:
            raise ValueError("positive_id must not appear in hard_negative_ids")
        if self.positive in self.hard_negatives:
            raise ValueError("positive text must not appear in hard_negatives")
        if len(set(self.hard_negative_ids)) != len(self.hard_negative_ids):
            raise ValueError("hard_negative_ids must be unique")
        return self


def _work_label_ta(work: str) -> str:
    return _WORK_TAMIL_NAMES.get(work, work)


def _extract_focus_terms(text: str, max_terms: int = 2) -> list[str]:
    """Pick informative Tamil terms from a verse (longest distinct words first)."""
    words = tokenize_tamil(text, include_char_ngrams=False)
    seen: set[str] = set()
    unique: list[str] = []
    for w in words:
        if w not in seen and len(w) >= 3:
            seen.add(w)
            unique.append(w)
    unique.sort(key=len, reverse=True)
    return unique[:max_terms] or words[:max_terms]


def build_default_questions(record: VerseRecord) -> list[str]:
    """Generate deterministic Tamil training queries from a verse (and its commentary).

    Produces:
    1. A thematic/keyword Tamil question anchored to the verse's key terms and section.
    2. A modern-Tamil meaning question when ``record.commentary`` is available.
    3. A lead-phrase question for multi-line verses (couplets/quatrains).
    """
    questions: list[str] = []
    work_ta = _work_label_ta(record.work)
    leaf_section = record.section.split("/")[-1].strip() if record.section else None
    terms = _extract_focus_terms(record.text, max_terms=2)

    if terms:
        joined_terms = " ".join(terms)
        if leaf_section:
            questions.append(
                normalize_line(f"{leaf_section} பகுதியில் '{joined_terms}' பற்றி {work_ta} என்ன கூறுகிறது?")
            )
        else:
            questions.append(
                normalize_line(f"'{joined_terms}' பற்றி {work_ta} என்ன அறிவுறுத்துகிறது?")
            )

    if record.commentary:
        snippet = normalize_line(record.commentary).rstrip(".")
        questions.append(normalize_line(f"'{snippet}' என்ற பொருளைத் தரும் {work_ta} பாடல் எது?"))

    lines = record.lines or record.text.splitlines()
    if len(lines) >= 2:
        lead_words = " ".join(tokenize_tamil(lines[0])[:3])
        if lead_words:
            questions.append(normalize_line(f"'{lead_words}' என்று தொடங்கும் {work_ta} பாடல் எது?"))

    return questions


def mine_hard_negatives(
    query: str,
    positive: VerseRecord,
    corpus: Sequence[VerseRecord],
    retriever: HybridRetriever,
    *,
    num_negatives: int = 2,
) -> list[VerseRecord]:
    """Mine hard negatives using hybrid retrieval confusion + same-section siblings.

    Priority order (excluding ``positive`` and duplicate texts):
    1. Top-ranked non-matching verses returned by ``HybridRetriever`` for *query*
       (lexically or semantically close confusers).
    2. Sibling verses from the same ``section`` and ``work`` (topically close).
    3. Remaining verses from the same ``work`` or broader corpus as fallback.
    """
    chosen: list[VerseRecord] = []
    seen_ids: set[str] = {positive.id or ""}
    seen_texts: set[str] = {positive.text}

    def try_add(candidate: VerseRecord) -> bool:
        cid = candidate.id or ""
        if cid in seen_ids or candidate.text in seen_texts:
            return False
        seen_ids.add(cid)
        seen_texts.add(candidate.text)
        chosen.append(candidate)
        return len(chosen) >= num_negatives

    # 1. Retriever confusers (BM25 + vector hybrid)
    hits = retriever.search(query, top_k=min(len(corpus), num_negatives * 4 + 3), mode="hybrid")
    for hit in hits:
        if try_add(hit.record):
            return chosen

    # 2. Same-section sibling verses
    if positive.section:
        for rec in corpus:
            if rec.work == positive.work and rec.section == positive.section:
                if try_add(rec):
                    return chosen

    # 3. Same-work fallback, then any other corpus verse
    for rec in corpus:
        if rec.work == positive.work:
            if try_add(rec):
                return chosen
    for rec in corpus:
        if try_add(rec):
            return chosen

    return chosen


def generate_triples(
    records: Sequence[VerseRecord],
    *,
    num_negatives: int = 2,
    question_fn: Callable[[VerseRecord], list[str]] = build_default_questions,
) -> list[TrainingTriple]:
    """Produce (query, positive, hard_negatives) triples for all verses in *records*."""
    if len(records) < 2:
        raise ValueError("At least 2 verse records are required to mine hard negatives.")

    retriever = HybridRetriever(records)
    triples: list[TrainingTriple] = []

    for rec in records:
        queries = question_fn(rec)
        for q_idx, query in enumerate(queries, start=1):
            negatives = mine_hard_negatives(
                query,
                rec,
                records,
                retriever,
                num_negatives=num_negatives,
            )
            if not negatives:
                continue
            triples.append(
                TrainingTriple(
                    id=f"{rec.id}:q{q_idx}",
                    query=query,
                    positive=rec.text,
                    hard_negatives=[n.text for n in negatives],
                    positive_id=rec.id or "",
                    hard_negative_ids=[n.id or "" for n in negatives],
                    work=rec.work,
                    section=rec.section,
                    strategy="hybrid_and_same_section",
                    hand_checked=False,
                )
            )

    return triples


def save_triples_jsonl(triples: Iterable[TrainingTriple], path: str | Path) -> int:
    """Write TrainingTriple entries to a UTF-8 JSONL file."""
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with file_path.open("w", encoding="utf-8", newline="\n") as handle:
        for triple in triples:
            handle.write(json.dumps(triple.model_dump(), ensure_ascii=False) + "\n")
            count += 1
    return count


def load_triples_jsonl(path: str | Path) -> list[TrainingTriple]:
    """Load and validate TrainingTriple entries from a UTF-8 JSONL file."""
    triples: list[TrainingTriple] = []
    file_path = Path(path)
    with file_path.open("r", encoding="utf-8") as handle:
        for line_num, raw_line in enumerate(handle, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                triples.append(TrainingTriple.model_validate(json.loads(stripped)))
            except Exception as exc:
                raise ValueError(f"Invalid triple at {file_path}:{line_num}: {exc}") from exc
    return triples


def _load_default_corpus() -> list[VerseRecord]:
    return (
        chunk_work_file("data/raw/aathichoodi_sample.txt", work_id="aathichoodi")
        + chunk_work_file("data/raw/thirukkural_sample.txt", work_id="thirukkural")
        + chunk_work_file("data/raw/naladiyar_sample.txt", work_id="naladiyar")
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate (query, positive, hard_negatives) embedding training triples."
    )
    parser.add_argument("--dataset", default=None, help="Input VerseRecord JSONL file.")
    parser.add_argument("--output", required=True, help="Output TrainingTriple JSONL file.")
    parser.add_argument("--num-negatives", type=int, default=2)
    args = parser.parse_args(argv)

    records = load_records_jsonl(args.dataset) if args.dataset else _load_default_corpus()
    triples = generate_triples(records, num_negatives=args.num_negatives)
    written = save_triples_jsonl(triples, args.output)
    print(f"Generated {written} training triple(s) -> {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
