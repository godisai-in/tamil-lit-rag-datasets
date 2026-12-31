# Embedding Fine-Tuning vs. Baseline Report

- **Baseline embedder**: `CharNgramEmbedder (offline baseline)`
- **Fine-tuned embedder**: `ContrastiveProjectionEmbedder (PyTorch InfoNCE)`
- **Indexed verses**: 15
- **Training triples**: 10
- **Evaluation questions**: 15
- **Training loss**: 1.9496 -> 0.6996 (25 epochs)
- **Decision (Wiki Principle #5)**: **KEEP baseline (fine-tuning did not improve metrics on this eval set)**

| Mode | Metric | Baseline | Fine-Tuned | Delta |
| --- | --- | ---: | ---: | ---: |
| `bm25` | MRR | 1.0000 | 1.0000 | +0.0000 |
| `bm25` | Recall@1 | 1.0000 | 1.0000 | +0.0000 |
| `bm25` | Recall@3 | 1.0000 | 1.0000 | +0.0000 |
| `bm25` | Recall@5 | 1.0000 | 1.0000 | +0.0000 |
| `vector` | MRR | 1.0000 | 1.0000 | +0.0000 |
| `vector` | Recall@1 | 1.0000 | 1.0000 | +0.0000 |
| `vector` | Recall@3 | 1.0000 | 1.0000 | +0.0000 |
| `vector` | Recall@5 | 1.0000 | 1.0000 | +0.0000 |
| `hybrid` | MRR | 1.0000 | 1.0000 | +0.0000 |
| `hybrid` | Recall@1 | 1.0000 | 1.0000 | +0.0000 |
| `hybrid` | Recall@3 | 1.0000 | 1.0000 | +0.0000 |
| `hybrid` | Recall@5 | 1.0000 | 1.0000 | +0.0000 |
