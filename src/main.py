from __future__ import annotations

import os
import sys
from pathlib import Path

from dotenv import load_dotenv

from src.epub_parser import parse_epub
from src.tts_client import create_client, text_to_speech, _split_text
from src.audio_writer import make_output_path, save_audio
from src.tui import select_epub, select_start_chapter, confirm_conversion, make_progress, console

_TEST_CHARS = 200


def main() -> None:
    load_dotenv()

    test_mode = "--test" in sys.argv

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

    if test_mode:
        _run_test(book, output_dir, model, voice, fmt, api_key)
        return

    from_chapter = select_start_chapter(book)
    chapters = [ch for ch in book.chapters if ch.index >= from_chapter]

    if not confirm_conversion(book, output_dir, fmt, from_chapter):
        console.print("Cancelled.")
        sys.exit(0)

    client = create_client(api_key)

    with make_progress() as progress:
        task = progress.add_task("Converting...", total=len(chapters))
        for chapter in chapters:
            num_chunks = len(_split_text(chapter.text))

            def on_chunk(i: int, total: int, ch=chapter, nc=num_chunks) -> None:
                progress.update(
                    task,
                    description=(
                        f"[cyan]{ch.index:02d}[/cyan] {ch.title[:35]}"
                        + (f" [dim](chunk {i}/{nc})[/dim]" if nc > 1 else "")
                    ),
                )

            audio = text_to_speech(
                client, chapter.text, model=model, voice=voice, fmt=fmt,
                on_chunk=on_chunk,
            )
            out_path = make_output_path(output_dir, book.title, chapter.index, chapter.title, fmt)
            save_audio(out_path, audio)
            progress.advance(task)

    console.print(
        f"\n[green]Done![/green] {len(chapters)} files saved to "
        f"[bold]{Path(output_dir) / book.title}/[/bold]"
    )


def _run_test(book, output_dir, model, voice, fmt, api_key) -> None:
    chapter = book.chapters[0]
    sample = chapter.text[:_TEST_CHARS]
    console.print(
        f"\n[yellow]Test mode[/yellow] — first {_TEST_CHARS} chars of "
        f"chapter '{chapter.title}'"
    )
    console.print(f"[dim]{sample}[/dim]\n")
    client = create_client(api_key)
    console.print("[dim]Calling TTS API...[/dim]")
    audio = text_to_speech(
        client, sample, model=model, voice=voice, fmt=fmt,
        on_chunk=lambda i, t: console.print(f"  chunk {i}/{t}"),
    )
    out_path = Path(output_dir) / "test_output.wav"
    save_audio(out_path, audio)
    console.print(f"[green]OK[/green] — {len(audio):,} bytes → {out_path}")


if __name__ == "__main__":
    main()
