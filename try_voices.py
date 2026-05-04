#!/usr/bin/env python3
"""
Sample multiple Kokoro zh voices on the first chapter of a book.

Usage:
    .venv/bin/python try_voices.py [book_index]

Outputs one WAV per voice into output/{book_title}/voice-samples/.
Edit ZH_VOICES below to change which voices are tested.
"""

import os
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from dotenv import load_dotenv
from rich.console import Console

from src.epub_parser import discover_epubs, parse_epub
from src.tts_client import create_pipelines, text_to_speech

# Voices to sample — edit this list to taste.
# Full list: zf_001–zf_099 (female), zm_009–zm_100 (male)
ZH_VOICES = [
    "zf_001", "zf_002", "zf_003", "zf_004", "zf_005",
    "zm_009", "zm_010", "zm_011", "zm_012", "zm_013",
]

SAMPLE_CHARS = 200
CONCURRENCY = 5


def main() -> None:
    load_dotenv()
    console = Console()

    input_dir = os.environ.get("INPUT_DIR", "./input")
    output_dir = os.environ.get("OUTPUT_DIR", "./output")
    fmt = os.environ.get("TTS_FORMAT", "wav")

    epubs = discover_epubs(input_dir)
    if not epubs:
        console.print("[red]No EPUBs found in input/[/red]")
        sys.exit(1)

    book_index = int(sys.argv[1]) - 1 if len(sys.argv) > 1 else 0
    epub = epubs[book_index]

    console.print(f"[dim]Parsing {epub.name}...[/dim]")
    book = parse_epub(epub)
    chapter = book.chapters[0]
    sample_text = chapter.text[:SAMPLE_CHARS]

    console.print(f"[dim]Loading Kokoro models...[/dim]")
    pipelines = create_pipelines()

    out_dir = Path(output_dir) / book.title / "voice-samples"
    out_dir.mkdir(parents=True, exist_ok=True)

    console.print(
        f"\nSampling [bold]{len(ZH_VOICES)}[/bold] voices — "
        f"{SAMPLE_CHARS} chars from ch.{chapter.index} \"{chapter.title}\"\n"
        f"Output: [bold]{out_dir}/[/bold]\n"
    )

    def run_voice(v: str) -> str:
        audio = text_to_speech(pipelines, sample_text, zh_voice=v, fmt=fmt)
        out_path = out_dir / f"{chapter.index:02d}-{v}.{fmt}"
        out_path.write_bytes(audio)
        return v

    with ThreadPoolExecutor(max_workers=CONCURRENCY) as executor:
        futures = {executor.submit(run_voice, v): v for v in ZH_VOICES}
        for future in as_completed(futures):
            v = futures[future]
            try:
                future.result()
                console.print(f"  [green]✓[/green] {v}")
            except Exception as exc:
                console.print(f"  [red]✗[/red] {v}: {exc}")

    console.print(f"\n[green]Done![/green] Listen and pick your favourite, then set TTS_ZH_VOICE in .env")


if __name__ == "__main__":
    main()
