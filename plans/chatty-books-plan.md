# chatty-books — EPUB to Audiobook Converter

## Context

The user wants a small Python CLI tool that converts decrypted EPUB ebooks into audio files using OpenAI's `gpt-4o-mini-tts` model (via a custom OpenAI-compatible endpoint). The key use case is hands-free listening while commuting or exercising. The tool needs a simple TUI for book/output selection, outputs one AAC audio file per chapter, and must be robust against the two EPUB structural patterns found in the actual input books.

---

## Investigation Findings

### EPUB Structure (from real books in input/)

All 4 books use a standard internal structure: `META-INF/container.xml` → `content.opf` (manifest + spine) + `toc.ncx` (chapter TOC).

**Two structural patterns found:**

| Book | File naming | Chapter pages |
|---|---|---|
| 連結 (Harari) | `Section####.xhtml` | Chapter title = SVG image page; text is in the *next* spine file |
| 心態致勝 (Mindset) | `Chapter#.xhtml` | Title + text together in one file |
| 阿共打來怎麼辦 | `bodymatter_#_#.xhtml` | NCX `src` has fragment ID (`#toc_index_1`) |
| 做自己的生命設計師 | `bodymatter_#_#.xhtml` | Same as above |

### Chapter Detection Strategy (NO LLM needed)

**Algorithm:**
1. Parse `toc.ncx` → ordered list of `(title, src_file)` using `navPoint` elements (flatten any hierarchy — treat all navPoints as chapters regardless of nesting depth)
2. Parse `content.opf` → ordered spine (list of file paths)
3. For each navPoint `i`:
   - Strip fragment from `src` (e.g., `file.xhtml#anchor` → `file.xhtml`)
   - Find that file's index `P[i]` in the spine
   - Chapter `i` = all spine files from `P[i]` up to (not including) `P[i+1]`
4. Extract text from all files in that range using BeautifulSoup (skip SVG-only pages)
5. Concatenate extracted text → full chapter text string (in memory only)

**Why this works:** The spine defines the canonical reading order. Each navPoint points to the *first* file of a chapter, so everything between two consecutive navPoints is one chapter's content. The Harari image-title-page issue is handled automatically — BeautifulSoup finds no `<p>` text there, resulting in empty string which doesn't affect concatenation.

**Fragment ID handling:** Strip everything after `#` before spine lookup. These fragments are just scroll anchors, not file splitters.

### OpenAI TTS API (`gpt-4o-mini-tts`)

- **Voice:** `cedar` is a valid voice (confirmed via OpenAI docs)
- **Formats:** `mp3`, `aac`, `opus`, `flac`, `wav`, `pcm` — AAC supported ✓
- **`instructions` parameter:** Supported by `gpt-4o-mini-tts` (NOT by tts-1/tts-1-hd)
- **Input limit:** 4096 characters per API call → chapters must be chunked
- **Client:** Modern `openai.OpenAI(base_url=..., api_key=...)` (SDK ≥ 1.0)

### Voice Instruction (Cedar narrator)

```
Speak as a calm, thoughtful book narrator — warm and conversational, like a knowledgeable friend sharing ideas with you. Maintain steady pacing with natural pauses at punctuation. Be clear and grounded, neither theatrical nor flat. When reading lists or quoted material, give them slight emphasis without exaggeration.
```

### Text Chunking

Large chapters (>4096 chars) must be split before TTS. Strategy:
- Split on paragraph breaks (`\n\n`) and accumulate until ~3800 chars
- One TTS call per chunk → collect audio bytes → concatenate into one file per chapter
- AAC (ADTS) byte concatenation is safe for audio players

---

## Project Structure

```
chatty-books/
├── .env                    # API endpoint + key (gitignored)
├── .env.example            # Template (committed)
├── .gitignore
├── requirements.txt
├── .venv/                  # Virtual environment (gitignored)
├── input/                  # Source EPUBs (already exists with books)
├── output/                 # Generated audio (gitignored)
├── plans/
│   └── chatty-books-plan.md  # This plan (copy in project repo)
├── src/
│   ├── __init__.py
│   ├── epub_parser.py      # EPUB parsing + chapter/text extraction
│   ├── tts_client.py       # OpenAI TTS calls + chunking
│   ├── audio_writer.py     # Save audio files to output/{book_title}/
│   ├── tui.py              # Rich-based TUI (file selection + progress)
│   └── main.py             # Entry point
└── tests/
    ├── __init__.py
    ├── test_epub_parser.py
    └── test_tts_client.py  # Unit tests (mock TTS calls)
```

### .env.example

```
TTS_API_BASE_URL=https://your-openai-compatible-endpoint/v1/
TTS_API_KEY=your-api-key-here
INPUT_DIR=./input
OUTPUT_DIR=./output
TTS_MODEL=gpt-4o-mini-tts
TTS_VOICE=cedar
TTS_FORMAT=aac
```

---

## Implementation Steps

### Step 0 — Init (done by Claude after plan approval)

- `git init` on main branch
- Create `.venv` and `requirements.txt`
- Commit: `Misc: Initialize project structure and tooling`

### Step 1 — EPUB Parser (`src/epub_parser.py`)

Key functions:
- `discover_epubs(input_dir) -> list[Path]` — recursively find `.epub` files
- `parse_epub(epub_path) -> EpubBook` — dataclass with title, author, chapters
- `_parse_spine(opf_xml) -> list[str]` — ordered file paths from OPF
- `_parse_toc(ncx_xml) -> list[Chapter]` — (title, src_file) from NCX navPoints
- `_extract_chapter_text(zip_file, files) -> str` — BeautifulSoup text from XHTML files
- `Chapter` dataclass: `index: int, title: str, text: str`

Unit tests in `tests/test_epub_parser.py`:
- Test NCX parsing with known fixture (can use the real books or a small synthetic NCX)
- Test spine parsing
- Test text extraction (assert actual Chinese text found from Mindset Chapter1)
- Test fragment stripping from src

### Step 2 — TTS Client (`src/tts_client.py`)

Key functions:
- `create_client(base_url, api_key) -> OpenAI`
- `text_to_speech(client, text, model, voice, fmt, instructions) -> bytes`
  - Splits text into ≤3800-char chunks at paragraph boundaries
  - Makes one API call per chunk, returns concatenated audio bytes
- `VOICE_INSTRUCTION` constant (the narrator instruction above)

**Development test:** Pass first 200 chars of a chapter, save to `output/test_sample.aac`, listen manually to verify API connectivity and voice quality.

Unit tests: Mock the OpenAI client, test chunking logic separately from API calls.

### Step 3 — Audio Writer (`src/audio_writer.py`)

Key functions:
- `make_output_path(output_dir, book_title, chapter_index, chapter_title, fmt) -> Path`
  - Sanitizes title for filesystem: remove punctuation, keep CJK chars
  - Format: `output/{book_title}/{index:02d}-{title}.{fmt}`
- `save_audio(path, audio_bytes)`

### Step 4 — TUI (`src/tui.py`)

Using `rich` (already installed):
- Display numbered list of discovered EPUB files (with book title from metadata)
- User types a number to select
- Show output folder path
- Confirm with Y/N
- Progress display per chapter during conversion (rich Progress bar)

### Step 5 — Main (`src/main.py`)

Wire everything together:
1. Load `.env` (python-dotenv)
2. Run TUI → get selected epub path
3. Parse EPUB → get chapters
4. For each chapter: call TTS → save audio
5. Print summary

---

## Dependency List (requirements.txt)

```
openai>=1.0
beautifulsoup4>=4.12
python-dotenv>=1.0
rich>=13.0  # already installed globally
pytest>=8.0
```

---

## Verification Plan

1. **Step 1 test:** `pytest tests/test_epub_parser.py -v` — all pass, Chinese chapter text correctly extracted
2. **Step 2 test:** Run TTS sample (first 200 chars) → listen to `output/test_sample.aac` manually
3. **Full book test:** Run on 連結 (Harari) — verify 15 audio files created in `output/連結/`
4. **TUI test:** Run `python src/main.py`, select a book interactively

---

## Confirmed Decisions

1. **Front/back matter filtering:** Auto-skip any navPoint whose extracted text is <100 chars (covers 版權頁, 封面, blank section openers)
2. **Part headers:** Include if they contain readable text (>100 chars); skip image-only part pages
3. **Audio format:** AAC default; fallback to MP3 if endpoint rejects AAC
4. **Virtual environment:** Create `.venv` inside the repo before any `pip install`
