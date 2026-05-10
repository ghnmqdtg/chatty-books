# chatty-books

Convert DRM-free EPUB ebooks into audiobooks using local or cloud TTS.

**Default backend:** [Kokoro-82M](https://github.com/hexgrad/kokoro) — runs fully offline on CPU (Apple Silicon friendly), no API key needed.  
**Fallback backend:** Google Gemini TTS — cloud quality, costs money, subject to rate limits.

---

## Features

- Parses EPUB files automatically — chapter titles and text extracted via NCX + spine, no manual setup
- Supports Traditional Chinese and English books; language is auto-detected per chunk
- One WAV file per chapter, saved to `output/{book_title}/`
- Rich terminal UI: book picker, chapter-start selector, live progress bar
- Resumes interrupted runs — skips chapters already exported
- Chunk-level PCM cache — if a chapter fails mid-way, completed chunks are reused on retry
- Parallel conversion (`TTS_CONCURRENCY`)
- `--test` mode — converts first 200 chars of 2 chapters to verify everything works
- `try_voices.py` — samples multiple Kokoro voices in parallel to help you pick one

---

## Requirements

- Python 3.10+
- macOS / Linux (Windows untested)
- DRM-free EPUBs in `input/` (subdirectories are fine)

---

## Setup

```bash
git clone https://github.com/Tweizh/chatty-books.git
cd chatty-books

python3 -m venv .venv
source .venv/bin/activate

pip install -r requirements.txt

cp .env.example .env
# Edit .env if you want to change voice or backend
```

Put your DRM-free `.epub` files anywhere inside `input/`.

---

## Usage

```bash
# Normal conversion
.venv/bin/python -m src.main

# Quick API / voice sanity check (200 chars × 2 chapters)
.venv/bin/python -m src.main --test

# Sample multiple voices to pick one
.venv/bin/python try_voices.py
```

Output is written to `output/{book_title}/`.

---

## Configuration (`.env`)

| Variable | Default | Description |
|---|---|---|
| `TTS_BACKEND` | `kokoro` | `kokoro` (local) or `gemini` (cloud) |
| `TTS_ZH_VOICE` | `zm_011` | Kokoro voice for Chinese text |
| `TTS_EN_VOICE` | `af_heart` | Kokoro voice for English text |
| `TTS_SPEED` | `1.0` | Kokoro playback speed |
| `TTS_FORMAT` | `wav` | Output audio format |
| `TTS_CONCURRENCY` | `3` | Parallel chapter workers |
| `INPUT_DIR` | `./input` | EPUB source directory |
| `OUTPUT_DIR` | `./output` | Audio output directory |
| `GOOGLE_API_KEY` | — | Required only for `TTS_BACKEND=gemini` |

### Picking a Kokoro voice

```bash
.venv/bin/python try_voices.py
```

This generates short clips for 10 voices (5 female `zf_*`, 5 male `zm_*`) into `output/{book}/voice-samples/`. Listen, then set `TTS_ZH_VOICE` in `.env`. The full list has 103 voices — edit `ZH_VOICES` in `try_voices.py` to try more.

---

## How it works

1. **EPUB parsing** — opens the ZIP, reads `META-INF/container.xml` → `content.opf` (spine) + `toc.ncx` (chapter list). Each NCX navPoint maps to a range of spine files; BeautifulSoup extracts the text.
2. **Text splitting** — chapters are split into ≤3000-character chunks at sentence boundaries (`。！？…!?.`).
3. **TTS** — each chunk is converted to PCM audio. Kokoro runs locally; Gemini is called via API.
4. **WAV assembly** — PCM chunks are concatenated and wrapped in a WAV container (24 kHz, mono, 16-bit).
5. **Caching** — each chunk's PCM is saved to `.cache/` inside the output folder. On resume, cached chunks are loaded instead of re-generated.

---

## Running tests

```bash
.venv/bin/python -m pytest tests/ -q
```

---

## Notes on audio quality

Kokoro is a capable open-source model but is not comparable to commercial cloud TTS for naturalness and prosody. For best results with Chinese text, try several `zm_*` (male) and `zf_*` (female) voices — quality varies significantly between them. Set `TTS_BACKEND=gemini` if you have a Google AI Studio key and want higher quality at the cost of per-token billing.
