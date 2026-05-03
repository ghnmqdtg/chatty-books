from __future__ import annotations

import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from rich.console import Console

from src.epub_parser import parse_epub
from src.tts_client import create_client, text_to_speech
from src.audio_writer import make_output_path, save_audio
from src.tui import select_epub, confirm_conversion, make_progress, console


def main() -> None:
    load_dotenv()

    input_dir = os.environ.get("INPUT_DIR", "./input")
    output_dir = os.environ.get("OUTPUT_DIR", "./output")
    model = os.environ.get("TTS_MODEL", "gemini-2.5-flash-preview-tts")
    voice = os.environ.get("TTS_VOICE", "Sadaltager")
    fmt = os.environ.get("TTS_FORMAT", "wav")
    api_key = os.environ.get("GOOGLE_API_KEY", "")

    if not api_key:
        console.print("[red]GOOGLE_API_KEY is not set in .env[/red]")
        sys.exit(1)

    epub_path = select_epub(input_dir)
    if epub_path is None:
        sys.exit(0)

    console.print(f"\n[dim]Parsing {epub_path.name}...[/dim]")
    book = parse_epub(epub_path)

    if not confirm_conversion(book, output_dir, fmt):
        console.print("Cancelled.")
        sys.exit(0)

    client = create_client(api_key)

    with make_progress() as progress:
        task = progress.add_task("Converting chapters...", total=len(book.chapters))
        for chapter in book.chapters:
            progress.update(task, description=f"[cyan]{chapter.index:02d}[/cyan] {chapter.title[:40]}")
            audio = text_to_speech(client, chapter.text, model=model, voice=voice, fmt=fmt)
            out_path = make_output_path(output_dir, book.title, chapter.index, chapter.title, fmt)
            save_audio(out_path, audio)
            progress.advance(task)

    console.print(f"\n[green]Done![/green] {len(book.chapters)} files saved to [bold]{Path(output_dir) / book.title}/[/bold]")


if __name__ == "__main__":
    main()
