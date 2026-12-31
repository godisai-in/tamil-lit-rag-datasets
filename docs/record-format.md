# Verse Record Format

This document defines the canonical dataset record format for Tamil literary texts used across the chunking, retrieval, evaluation, and embedding fine-tuning stages.

Datasets are stored as **UTF-8 JSON Lines (`.jsonl`)** — one JSON object per line, with Tamil text encoded in **Unicode NFC** without altering the original wording.

---

## Schema Fields

| Field | Type | Required | Description |
|---|---|---|---|
| `id` | `string \| null` | No | Stable unique identifier (e.g. `aathichoodi:1` or `thirukkural:1:1`). Auto-generated from `work`, `verse`, and `line` if omitted. |
| `work` | `string` | Yes | Name of the literary work (e.g. `"Aathichoodi"`, `"Thirukkural"`, `"Naladiyar"`). |
| `section` | `string \| null` | No | Section, chapter, or hierarchy path (e.g. `"uyir varukkam"`, `"அறத்துப்பால் / பாயிரவியல் / கடவுள் வாழ்த்து"`). |
| `verse` | `integer` (`>= 1`) | Yes | 1-indexed verse number within the work. |
| `line` | `integer \| null` (`>= 1`) | No | 1-indexed line number when a record represents a single line. Leave `null` for full-verse retrieval records. |
| `lines` | `array[string] \| null` | No | Ordered individual lines of the verse (1 for Aathichoodi, 2 for Thirukkural, 4 for Naladiyar). Auto-populated from `text` if omitted. |
| `text` | `string` | Yes | NFC-normalised Tamil text of the verse (multi-line verses separated by `\n`). |
| `commentary` | `string \| null` | No | Optional plain-Tamil or scholarly commentary/explanation. Set to `null` when unavailable. |
| `source` | `string` | Yes | URL or citation identifying where the text came from. |
| `licence` | `string` | Yes | Reuse licence for the text and its source transcription. |

### Verse vs. Line Granularity

* **Default (verse-level)**: Each record represents one complete verse (`line: null`), keeping the literary unit intact for retrieval. `text` contains the complete verse and `lines` preserves each individual poetic line.
* **Line-level (optional)**: If a downstream task needs per-line citations or alignment, set `line` to the 1-indexed line number within `verse` and put that line in `text`.

---

## Machine-Readable Schema & Validator

* **JSON Schema**: [`schemas/verse_record.schema.json`](../schemas/verse_record.schema.json)
* **Pydantic v2 model**: [`src/tamil_lit_rag/schema.py`](../src/tamil_lit_rag/schema.py)
* **Sample records**: [`data/samples/verse_records.jsonl`](../data/samples/verse_records.jsonl)

Validate any `.jsonl` file from the repository root:

```bash
PYTHONPATH=src python -m tamil_lit_rag.schema data/samples/verse_records.jsonl
```

---

## Sample Records

### 1. Single-Line Verse (Aathichoodi)

```json
{
  "id": "aathichoodi:1",
  "work": "Aathichoodi",
  "section": "uyir varukkam",
  "verse": 1,
  "line": null,
  "lines": ["அறம் செய விரும்பு"],
  "text": "அறம் செய விரும்பு",
  "commentary": null,
  "source": "https://ta.wikisource.org/wiki/%E0%AE%86%E0%AE%A4%E0%AF%8D%E0%AE%A4%E0%AE%BF%E0%AE%9A%E0%AF%82%E0%AE%9F%E0%AE%BF",
  "licence": "Public Domain (text); CC BY-SA 4.0 (Tamil Wikisource)"
}
```

### 2. Two-Line Couplet with Commentary (Thirukkural)

```json
{
  "id": "thirukkural:1",
  "work": "Thirukkural",
  "section": "அறத்துப்பால் / பாயிரவியல் / கடவுள் வாழ்த்து",
  "verse": 1,
  "line": null,
  "lines": [
    "அகர முதல எழுத்தெல்லாம் ஆதி",
    "பகவன் முதற்றே உலகு."
  ],
  "text": "அகர முதல எழுத்தெல்லாம் ஆதி\nபகவன் முதற்றே உலகு.",
  "commentary": "எழுத்துக்கள் எல்லாம் அகரத்தை அடிப்படையாகக் கொண்டிருக்கின்றன; அதுபோல உலகம் கடவுளை அடிப்படையாகக் கொண்டிருக்கிறது.",
  "source": "https://ta.wikisource.org/wiki/%E0%AE%A4%E0%AE%BF%E0%AE%B0%E0%AF%81%E0%AE%95%E0%AF%8D%E0%AE%95%E0%AF%81%E0%AE%B1%E0%AE%B3%E0%AF%8D,_%E0%AE%AE%E0%AF%82%E0%AE%B2%E0%AE%AE%E0%AF%8D",
  "licence": "Public Domain (text); CC BY-SA 4.0 (Tamil Wikisource)"
}
```

### 3. Four-Line Quatrain (Naladiyar)

```json
{
  "id": "naladiyar:1",
  "work": "Naladiyar",
  "section": "அறத்துப்பால் / துறவறவியல் / செல்வம் நிலையாமை",
  "verse": 1,
  "line": null,
  "lines": [
    "அறுசுவை உண்டி அமர்ந்தில்லாள் ஊட்ட",
    "மறுசிகை நீக்கி உண்டாரும் - வறிஞராய்ச்",
    "சென்றிரப்பர் ஓரிடத்துக் கூழெனின் செல்வமொன்று",
    "உண்டாக வைக்கற்பாற் றன்று."
  ],
  "text": "அறுசுவை உண்டி அமர்ந்தில்லாள் ஊட்ட\nமறுசிகை நீக்கி உண்டாரும் - வறிஞராய்ச்\nசென்றிரப்பர் ஓரிடத்துக் கூழெனின் செல்வமொன்று\nஉண்டாக வைக்கற்பாற் றன்று.",
  "commentary": null,
  "source": "https://ta.wikisource.org/wiki/%E0%AE%A8%E0%AE%BE%E0%AE%B2%E0%AE%9F%E0%AE%BF%E0%AE%AF%E0%AE%BE%E0%AE%B0%E0%AF%8D",
  "licence": "Public Domain (text); CC BY-SA 4.0 (Tamil Wikisource)"
}
```
