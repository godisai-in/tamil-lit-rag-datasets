# Tamil Literature RAG Dataset Generator

Built for the **GoDisai × Kaniyam Foundation** open-source internship (`tossconf/TossHack26-ProblemStatements#1` / `godisai-in/tamil-lit-rag-datasets`).

## What It Does
Takes raw Tamil literary text (paste, upload `.txt` / `.md`, or load any of the 3 built-in public-domain works), preserves literary structure (verse-level atomic units + sections + optional commentaries), and produces:
1. **`data/processed/verses.jsonl`** — NFC-normalized verse records for RAG indexing
2. **`data/processed/training_triples.jsonl`** — `(query, positive, hard_negatives)` triples for embedding model fine-tuning
3. **`data/processed/eval_report.md` / `.json`** — Side-by-side **Recall@1 / @3 / @5 / @10** and **MRR** for both a **Hand-Written Benchmark** (modern Tamil, Tanglish, English) and an **Auto-Generated Smoke Test**
4. **FastAPI + Web UI** — Load *Aathichoodi*, *Thirukkural*, or *Naladiyar*, upload `.txt`/`.md` files, preview chunks, build datasets, test RAG queries live, and download JSONL exports

## Architecture

```
Source text + licence
   → Unicode NFC Normalizer (src/tamil_lit_rag/normalizer.py)
   → Structure-aware Chunker (src/tamil_lit_rag/chunker.py)
   → Verse Records (verses.jsonl)
       ├── Inverted-Index Question & Hard-Negative Generator → training_triples.jsonl
       └── BM25 Index + Vector Index → Weighted RRF (0.75 Vec / 0.25 BM25, skips BM25=0)
             → FastAPI API & Web UI (api.py + static/index.html)
             → Dual Evaluation Report (evaluator.py + data/eval/manual_queries.jsonl)
```

> **Offline-first with automatic neural upgrade:** Out of the box, the vector index uses a pure-Python Tamil character n-gram (3–5) + token TF-IDF cosine backend with inverted postings. Installing `requirements-ml.txt` automatically upgrades it to `sentence-transformers` (`intfloat/multilingual-e5-small`) with E5 `passage:` / `query:` prefixes.

## Built-In Tamil Works (`data/raw/`)
- **Aathichoodi** (Avvaiyar) — `aathichoodi_sample.txt` (18 verses) / `aathichoodi_full.txt` (109 lines)
- **Thirukkural** (Thiruvalluvar) — `thirukkural_sample.txt` (9 couplets) / `thirukkural_full.txt` (1,330 couplets across 133 *athigarams*)
- **Naladiyar** (Samana Munivargal) — `naladiyar_sample.txt` (6 *venba*) / `naladiyar_full.txt` (400 *venba* stanzas)

The API automatically loads `*_full.txt` when present and falls back cleanly to `*_sample.txt`.

## Benchmark Progression (Full 1,330-Verse *Thirukkural*)

Evaluated on **8 realistic hand-written queries** (`data/eval/manual_queries.jsonl` — modern Tamil paraphrases and English) across all **1,330 couplets**:

| Experiment | Recall@1 | Recall@3 | Recall@5 | Recall@10 | MRR |
|---|---:|---:|---:|---:|---:|
| Offline TF-IDF — Vector | `25.0%` | `37.5%` | `37.5%` | `37.5%` | `0.2917` |
| Offline TF-IDF — Hybrid (50/50 RRF) | `0.0%` | `0.0%` | `0.0%` | `37.5%` | `0.0482` |
| `multilingual-e5-small` — **BM25** | `0.0%` | `0.0%` | `0.0%` | `0.0%` | `0.0000` |
| `multilingual-e5-small` — **Vector** | **`37.5%`** | **`50.0%`** | `50.0%` | `50.0%` | **`0.4167`** |
| `multilingual-e5-small` — Hybrid (50/50 RRF) | `0.0%` | `25.0%` | `25.0%` | **`62.5%`** | `0.1692` |
| `multilingual-e5-small` — **Hybrid (0.75 / 0.25 RRF)** | `12.5%` | `37.5%` | `37.5%` | `50.0%` | **`0.2431`** |

*(On the 150-query auto-generated smoke test, BM25 scores `1.0000`, `multilingual-e5-small` Vector scores `0.9599`, and Hybrid RRF scores `0.9922`—demonstrating why synthetic commentary-derived queries alone hide real-world Tamil retrieval failures.)*

### Key Findings
- **Why BM25 scored `0.0000`:** Tamil is agglutinative—exact whole-word matching misses suffixed forms and modern-Tamil/English paraphrases.
- **Why `multilingual-e5-small` jumped +43% over TF-IDF (`0.2917` → `0.4167` MRR):** Cross-lingual semantic embeddings bridge modern Tamil, English, and classical Tamil.
- **Why weighted RRF (`0.75 / 0.25`, ignoring BM25=0) jumped +44% over 50/50 RRF (`0.1692` → `0.2431` MRR):** Stopping zero-score BM25 matches from voting equally keeps semantic `#1` hits from being buried, though noisy non-zero matches on common question words still nudge some close `#1` hits down.

## Quick Start

```powershell
# 1. Create and activate a virtual environment
python -m venv .venv
.venv\Scripts\Activate.ps1

# 2. Install lightweight core dependencies (includes python-multipart for file uploads)
pip install -r requirements.txt

# 3. Run automated tests
python -m unittest discover -s tests -v

# 4. Launch the API + Web UI
$env:PYTHONPATH = "src"
uvicorn tamil_lit_rag.api:app --reload --port 8000
```

Open **http://localhost:8000** in your browser.

## Loading the Full Public-Domain Corpora (`scripts/convert_corpora.py`)

Download these public-domain / open-source files into `data/external/`:
- **Thirukkural (1,330 couplets, Apache-2.0):** `thirukkural.json` and `detail.json` from [tk120404/thirukkural](https://github.com/tk120404/thirukkural)
- **Aathichoodi (109 lines):** `aathicudi.json` from [tk120404/Aathichudi](https://github.com/tk120404/Aathichudi)
- **Naladiyar (400 *venba* stanzas):** `pmuni0016.html` from [Project Madurai](https://www.projectmadurai.org/pm_etexts/utf8/pmuni0016.html)

Then convert them into `data/raw/*_full.txt`:

```powershell
python scripts/convert_corpora.py
```

The script uses only Python standard library modules (`urllib` not required—offline local conversion) and formats all 3 works into `# section` headers, numbered verses, and `பொருள்:` commentaries (`1,839` verses total).

## Optional: Dense Multilingual Embeddings & Fine-Tuning (Issue #9)

```powershell
pip install -r requirements-ml.txt
$env:PYTHONPATH = "src"
python -m tamil_lit_rag.finetune --triples data/processed/training_triples.jsonl --output models/tamil-lit-e5
```

## API Endpoints
| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/api/health` | Status, loaded work, active vector backend & available samples |
| `GET` | `/api/samples` | List built-in public-domain Tamil works (indicates full vs sample) |
| `GET` | `/api/sample/{sample_id}` | Load `aathichoodi`, `thirukkural`, or `naladiyar` |
| `POST` | `/api/upload-text` | Upload a UTF-8 `.txt` or `.md` file (max 5 MB) |
| `POST` | `/api/preview-chunks` | Preview normalized verse chunks |
| `POST` | `/api/build-dataset` | Generate JSONL datasets, build indexes, run benchmarks |
| `POST` | `/api/search` | Query using `hybrid` (weighted RRF), `bm25`, or `vector` |
| `GET` | `/api/evaluate` | Latest smoke-test + manual benchmark metrics |
| `GET` | `/api/evaluate/manual` | Per-query pass/miss rank breakdown for `manual_queries.jsonl` |
| `GET` | `/api/export/verses` | Download `verses.jsonl` |
| `GET` | `/api/export/triples` | Download `training_triples.jsonl` |

## Mapping to GoDisai Repository Issues
- **#1** Public-domain works & licences → `data/raw/`, `scripts/convert_corpora.py`
- **#2** Record schema → `src/tamil_lit_rag/schema.py`
- **#3** Unicode NFC normalization → `src/tamil_lit_rag/normalizer.py`
- **#4** Structure-aware chunker → `src/tamil_lit_rag/chunker.py`
- **#5** Question + hard-negative triples → `src/tamil_lit_rag/dataset_builder.py`
- **#6** BM25 + Vector + weighted RRF baseline → `src/tamil_lit_rag/retriever.py`
- **#7** Recall@K & MRR evaluation → `src/tamil_lit_rag/evaluator.py`, `data/eval/manual_queries.jsonl`
- **#8** FastAPI + web UI + file upload → `src/tamil_lit_rag/api.py`, `static/index.html`
- **#9** Fine-tuning scaffold → `src/tamil_lit_rag/finetune.py`
