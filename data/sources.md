# Source Texts and Reuse Licences

This file records the first three Tamil literary works chosen for the dataset pipeline, where each text comes from, and the licence that permits reuse and redistribution.

## Why These Three Works

These three classical works were selected to cover **three distinct Tamil poetic structures** so the record schema (`#2`) and structure-aware chunker (`#4`) are tested against varied literary layouts from the start:

1. **Aathichoodi (ஆத்திசூடி)** — Single-line aphorisms grouped by Tamil alphabetical sections (*varukkam*). Matches the repository's reference example.
2. **Thirukkural (திருக்குறள்)** — Two-line couplets (*kural venba*) organised in a three-level hierarchy (*paal* → *iyal* → *athikaaram* → *kural*).
3. **Naladiyar (நாலடியார்)** — Four-line quatrains (*venba*) organised in chapters (*paal* → *iyal* → *athikaaram* → *verse*), validating multi-line stanza chunking.

---

## Works Registry

| # | Work (English / Tamil) | Author / Attribution | Structure | Verse Count | Primary Source | Original Text Status | Source Platform Licence |
|---|---|---|---|---:|---|---|---|
| 1 | **Aathichoodi** (`ஆத்திசூடி`) | Avvaiyar (ஔவையார்) | Section (*varukkam*) → 1-line verse | 109 | [Tamil Wikisource — ஆத்திசூடி](https://ta.wikisource.org/wiki/%E0%AE%86%E0%AE%A4%E0%AF%8D%E0%AE%A4%E0%AE%BF%E0%AE%9A%E0%AF%82%E0%AE%9F%E0%AE%BF) (`pageid: 51`) | Public Domain | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) |
| 2 | **Thirukkural** (`திருக்குறள்`) | Thiruvalluvar (திருவள்ளுவர்) | *Paal* → *Iyal* → *Athikaaram* → 2-line couplet | 1,330 | [Tamil Wikisource — திருக்குறள், மூலம்](https://ta.wikisource.org/wiki/%E0%AE%A4%E0%AE%BF%E0%AE%B0%E0%AF%81%E0%AE%95%E0%AF%8D%E0%AE%95%E0%AF%81%E0%AE%B1%E0%AE%B3%E0%AF%8D,_%E0%AE%AE%E0%AF%82%E0%AE%B2%E0%AE%AE%E0%AF%8D) (`pageid: 52`) | Public Domain | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) |
| 3 | **Naladiyar** (`நாலடியார்`) | Samana Munivargal (சமண முனிவர்கள்) | *Paal* → *Iyal* → *Athikaaram* → 4-line quatrain | 400 | [Tamil Wikisource — நாலடியார்](https://ta.wikisource.org/wiki/%E0%AE%A8%E0%AE%BE%E0%AE%B2%E0%AE%9F%E0%AE%BF%E0%AE%AF%E0%AE%BE%E0%AE%B0%E0%AF%8D) (`pageid: 847`) | Public Domain | [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) |

---

## Licensing and Reuse Notes

* **Original literary texts**: All three works are classical Tamil texts composed centuries ago and are in the **Public Domain** worldwide.
* **Digital transcription and formatting**: Texts retrieved from **Tamil Wikisource** (`ta.wikisource.org`) are distributed under the **Creative Commons Attribution-ShareAlike 4.0 International (CC BY-SA 4.0)** licence (for any editorial markup/transcription contributions) in addition to the underlying public-domain status of the classical texts.
* **Attribution requirement**: Every generated verse record retains the `source` URL and `licence` field (`Public Domain (text); CC BY-SA 4.0 (Tamil Wikisource)`), ensuring downstream users of our retrieval and fine-tuning datasets can verify provenance and comply with attribution requirements.
* **Machine-readable copy**: See [`data/sources.json`](sources.json) for the structured version consumed by the dataset pipeline.
