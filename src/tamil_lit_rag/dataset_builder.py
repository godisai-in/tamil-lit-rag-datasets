"""Dataset generator for both retrieval (verses.jsonl) and embedding fine-tuning (triples.jsonl).

Uses deterministic Tamil-aware question templates + inverted-index hard-negative mining
so even full 1,330-verse Thirukkural builds in seconds instead of O(N^2) pairwise scans.
"""

import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Set

from .schema import VerseRecord, TrainingTriple


_WORD_RE = re.compile(r"[\w\u0B80-\u0BFF]+", re.UNICODE)


def tokenize_tamil(text: str) -> List[str]:
    """Simple Unicode-safe tokenizer preserving Tamil combining vowel marks."""
    return [tok.lower() for tok in _WORD_RE.findall(text)]


def _select_hard_negatives_fast(
    idx: int,
    records: List[VerseRecord],
    token_sets: List[Set[str]],
    token_to_docs: Dict[str, List[int]],
    section_to_docs: Dict[str, List[int]],
    k: int = 3,
) -> List[VerseRecord]:
    """Select the most confusable non-matching verses using inverted postings (fast on 1,330+ verses)."""
    target = records[idx]
    target_tokens = token_sets[idx]
    target_len = len(target_tokens)

    # Count shared tokens only across docs that actually share at least one token
    shared_counts: Counter = Counter()
    for tok in target_tokens:
        postings = token_to_docs.get(tok)
        # Skip ultra-common stopwords (> 30% of corpus) for speed and better hard negatives
        if postings and len(postings) <= max(20, int(len(records) * 0.3)):
            for doc_idx in postings:
                if doc_idx != idx:
                    shared_counts[doc_idx] += 1

    # Always include same-section neighbors as candidate hard negatives
    same_section_docs = section_to_docs.get(target.section, [])
    candidate_ids = set(shared_counts.keys())
    for doc_idx in same_section_docs:
        if doc_idx != idx:
            candidate_ids.add(doc_idx)

    scored = []
    for doc_idx in candidate_ids:
        shared = shared_counts.get(doc_idx, 0)
        union = target_len + len(token_sets[doc_idx]) - shared
        jaccard = (shared / union) if union else 0.0
        same_sec = 0.15 if records[doc_idx].section == target.section else 0.0
        scored.append((jaccard + same_sec, records[doc_idx].verse, doc_idx))

    scored.sort(key=lambda item: (-item[0], item[1]))
    chosen = [records[doc_idx] for _, _, doc_idx in scored[:k]]

    # Fallback if a verse had zero token overlap and was alone in its section
    if len(chosen) < k:
        chosen_ids = {r.id for r in chosen} | {target.id}
        for rec in records:
            if rec.id not in chosen_ids:
                chosen.append(rec)
                chosen_ids.add(rec.id)
                if len(chosen) == k:
                    break
    return chosen


def _generate_queries_for_verse(record: VerseRecord, max_queries: int = 2) -> List[str]:
    """Create natural Tamil & semantic retrieval queries for a verse."""
    queries: List[str] = []
    first_line = record.text.split("\n")[0].strip()
    tokens = tokenize_tamil(record.text)

    if record.commentary:
        queries.append(f"{record.commentary} என்ற பொருள் தரும் {record.work} வரி எது?")
        queries.append(f"{record.work} {record.section} - {record.commentary}")
    else:
        queries.append(f"{record.work} {record.section} பாடல் {record.verse} என்ன?")
        if len(tokens) >= 2:
            key_phrase = " ".join(tokens[:2])
            queries.append(f"'{key_phrase}' எனத் தொடங்கும் {record.work} வரி")

    queries.append(f"{first_line} விளக்கம்")

    seen = set()
    unique_queries = []
    for q in queries:
        if q not in seen:
            seen.add(q)
            unique_queries.append(q)
    return unique_queries[:max_queries]


def generate_training_triples(
    records: List[VerseRecord],
    num_hard_negatives: int = 3,
    questions_per_verse: int = 2,
) -> List[TrainingTriple]:
    """Generate (query, positive, hard_negatives) triples for embedding fine-tuning."""
    if not records:
        return []

    token_sets: List[Set[str]] = [
        set(tokenize_tamil(f"{rec.text} {rec.commentary or ''}"))
        for rec in records
    ]
    token_to_docs: Dict[str, List[int]] = defaultdict(list)
    section_to_docs: Dict[str, List[int]] = defaultdict(list)
    for idx, rec in enumerate(records):
        for tok in token_sets[idx]:
            token_to_docs[tok].append(idx)
        section_to_docs[rec.section].append(idx)

    triples: List[TrainingTriple] = []
    for idx, rec in enumerate(records):
        hard_negs = _select_hard_negatives_fast(
            idx, records, token_sets, token_to_docs, section_to_docs, k=num_hard_negatives
        )
        queries = _generate_queries_for_verse(rec, max_queries=questions_per_verse)
        for q_idx, query in enumerate(queries, start=1):
            triples.append(
                TrainingTriple(
                    id=f"{rec.id}:q{q_idx}",
                    query=query,
                    positive_id=rec.id,
                    positive_text=rec.text,
                    hard_negative_ids=[n.id for n in hard_negs],
                    hard_negative_texts=[n.text for n in hard_negs],
                    work=rec.work,
                    section=rec.section,
                    source="auto-generated",
                    generation_method="template+lexical-hard-negative",
                )
            )
    return triples


def save_jsonl(items: list, output_path: Path) -> Path:
    """Persist a list of Pydantic models to UTF-8 JSONL (ensure_ascii=False for Tamil)."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        for item in items:
            line = item.model_dump_json() if hasattr(item, "model_dump_json") else json.dumps(item, ensure_ascii=False)
            f.write(line + "\n")
    return output_path


def load_jsonl(input_path: Path) -> List[dict]:
    """Load UTF-8 JSONL rows from disk."""
    rows: List[dict] = []
    with input_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows
