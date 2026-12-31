# Tamil literature datasets for RAG

Turn Tamil literary texts into datasets for retrieval and embedding fine-tuning.

## Problem

Retrieval systems built on Tamil literature work poorly because there are few structured, ready to use datasets.

## How it works

A user pastes or uploads a text such as Aathichoodi. The tool normalises Unicode (NFC), splits it by verse and section, produces one dataset for retrieval (`VerseRecord` JSONL) and one for embedding fine-tuning (`query`, `positive`, `hard_negatives` triples), and offers a web test screen to ask questions and export both datasets.

Stack: Python, FastAPI, Pydantic, NumPy, scikit-learn, PyTorch, Hugging Face (`sentence-transformers`).

## Quickstart

```bash
pip install -e .
# Optional: for Hugging Face neural embeddings & fine-tuning
pip install -e ".[ml]"

# Run the API and basic web test screen
PYTHONPATH=src uvicorn tamil_lit_rag.api:app --reload
# Open http://127.0.0.1:8000
```

## CLI Commands

```bash
# Validate verse records
PYTHONPATH=src python -m tamil_lit_rag.schema data/samples/verse_records.jsonl

# Chunk a raw Tamil text using verified provenance from data/sources.json
PYTHONPATH=src python -m tamil_lit_rag.chunker --input data/raw/aathichoodi_sample.txt --work-id aathichoodi --output data/processed/aathichoodi.jsonl

# Query with BM25 + vector hybrid search (RRF)
PYTHONPATH=src python -m tamil_lit_rag.retrieval --query "சினம் ஆறுவது" --mode hybrid

# Evaluate Recall@K and MRR
PYTHONPATH=src python -m tamil_lit_rag.evaluate --questions eval/questions.jsonl --ks 1 3 5 --output-md eval/baseline_report.md

# Generate contrastive training triples with hard negatives
PYTHONPATH=src python -m tamil_lit_rag.triples --output data/processed/triples.jsonl --num-negatives 2

# Fine-tune and compare with baseline
PYTHONPATH=src python -m tamil_lit_rag.finetune --backend torch-projection --triples data/samples/training_triples_checked.jsonl --questions eval/questions.jsonl

# Run the full test suite
PYTHONPATH=src python -m unittest discover -s tests -v
```

## Deliverables & Documentation

- **Sources & licences**: [`data/sources.md`](data/sources.md) · [`data/sources.json`](data/sources.json)
- **Record schema**: [`docs/record-format.md`](docs/record-format.md) · [`schemas/verse_record.schema.json`](schemas/verse_record.schema.json)
- **Training triples**: [`docs/training-triples.md`](docs/training-triples.md) · [`data/samples/training_triples_checked.jsonl`](data/samples/training_triples_checked.jsonl)
- **Evaluation reports**: [`eval/baseline_report.md`](eval/baseline_report.md) · [`eval/finetune_comparison_report.md`](eval/finetune_comparison_report.md)

Problem statement: https://github.com/tossconf/TossHack26-ProblemStatements/issues/1

Part of the GoDisai and Kaniyam Foundation open source internship.

See the Issues tab for the work items and [CONTRIBUTING.md](CONTRIBUTING.md) before you start.
