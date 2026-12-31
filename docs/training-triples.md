# Embedding Training Triples (`query`, `positive`, `hard_negatives`)

This dataset format powers contrastive embedding fine-tuning (e.g. `MultipleNegativesRankingLoss` or `TripletLoss` in `sentence-transformers`).

## How Triples Are Generated

1. **Question generation**: For each `VerseRecord`, [`src/tamil_lit_rag/triples.py`](../src/tamil_lit_rag/triples.py) generates Tamil queries from:
   - The verse's section name and informative Tamil keywords.
   - Plain-Tamil `commentary` (when available), teaching the model to map modern Tamil questions to classical verses.
   - Opening phrases for multi-line verses (couplets and quatrains).
   - Callers can also pass a custom `question_fn` (such as an LLM paraphraser) into `generate_triples()`.
2. **Hard-negative mining**: Instead of picking random unrelated verses, `mine_hard_negatives()` selects:
   - Top non-matching confusers returned by our `HybridRetriever` (BM25 + vector).
   - Sibling verses from the same `section` and `work` (topically similar, different meaning).
3. **Leakage checks**: `TrainingTriple` rejects any record where `positive_id` appears in `hard_negative_ids`, `positive` text matches any negative, or negative IDs are duplicated.

## Hand-Checked Sample

[`data/samples/training_triples_checked.jsonl`](../data/samples/training_triples_checked.jsonl) contains **10 hand-verified triples** (`hand_checked: true`) across **Aathichoodi**, **Thirukkural**, and **Naladiyar**, checked to confirm:
- Each Tamil question is natural and accurately answered by `positive`.
- Every hard negative is closely related in theme/vocabulary (e.g. same chapter) without answering the question.

## CLI Usage

```bash
PYTHONPATH=src python -m tamil_lit_rag.triples --output data/processed/triples.jsonl --num-negatives 2
```
