# CLAUDE.md — chatty-books

## Project overview

CLI tool that converts DRM-free EPUB ebooks to WAV audiobooks. Two TTS backends:
- **Kokoro** (default) — local, offline, no API key, 24 kHz mono PCM output
- **Gemini** — cloud, higher quality, requires `GOOGLE_API_KEY`, subject to rate limits

Entry point: `src/main.py` → `python -m src.main`

## Source layout

```
src/
  epub_parser.py   — EPUB → EpubBook dataclass (title, author, chapters)
  tts_client.py    — TTS backends + text chunking + PCM→WAV
  audio_writer.py  — output path generation and file save
  tui.py           — Rich-based terminal UI
  main.py          — orchestration, ThreadPoolExecutor, CLI flags
tests/
  test_epub_parser.py
  test_tts_client.py
  test_audio_writer.py
try_voices.py      — standalone voice sampler script
```

## Key conventions

- **No files written to disk during parsing** — all EPUB text stays in memory
- **Output paths** — `output/{book_title}/{index:02d}-{chapter_title}.wav`; sanitized with `_sanitize()` in `audio_writer.py` which preserves CJK characters and full-width spaces (U+3000)
- **Chunk cache** — `output/{book_title}/.cache/{chapter_index:02d}/` holds per-chunk `.pcm` files during conversion; deleted on chapter success
- **Skip-if-exists** — chapters with an existing WAV are skipped at startup, not re-converted
- **Language detection** — `_detect_lang()` in `tts_client.py` checks CJK ratio (>15% → zh pipeline); called per chunk, not per chapter

## Running

```bash
source .venv/bin/activate
python -m src.main           # interactive
python -m src.main --test    # 200-char smoke test, 2 chapters
python try_voices.py         # voice sampler
pytest tests/ -q             # unit tests
```

## Environment variables

Loaded from `.env` via `python-dotenv`. See `.env.example` for all keys. Key ones:

| Var | Default | Notes |
|---|---|---|
| `TTS_BACKEND` | `kokoro` | `kokoro` or `gemini` |
| `TTS_ZH_VOICE` | `zm_011` | Kokoro zh voice name |
| `TTS_CONCURRENCY` | `3` | Thread pool size |
| `GOOGLE_API_KEY` | — | Gemini only |

## Adding a new TTS backend

1. Add a `create_*` function that returns something other than `dict` or `genai.Client`
2. Add a `_generate_chunk_*` function returning raw PCM bytes (24 kHz mono int16)
3. Add a dispatch branch in `text_to_speech()` in `tts_client.py`
4. Add `TTS_BACKEND=<name>` handling in `main.py`

## Known issues / caveats

- Kokoro MPS (Apple Silicon GPU) is **slower** than CPU due to unsupported ops falling back — always use `device="cpu"`
- Gemini has a 10k token/min quota on free tier; running 5 parallel chapters exhausts it quickly; use `TTS_CONCURRENCY=1` or `2` if hitting 429s
- EPUB structure varies: some books use SVG image pages for chapter titles — these produce empty text and are auto-filtered (< 100 chars threshold in `_build_chapters`)
