from __future__ import annotations

import os
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from dotenv import load_dotenv

from src.epub_parser import parse_epub, Chapter
from src.tts_client import create_client, create_pipelines, text_to_speech
from src.audio_writer import make_output_path, save_audio
from src.tui import select_epub, select_start_chapter, confirm_conversion, make_progress, console

_TEST_CHARS = 200


def main() -> None:
    load_dotenv()

    test_mode = "--test" in sys.argv

    input_dir = os.environ.get("INPUT_DIR", "./input")
    output_dir = os.environ.get("OUTPUT_DIR", "./output")
    fmt = os.environ.get("TTS_FORMAT", "wav")
    backend = os.environ.get("TTS_BACKEND", "kokoro")

    # Kokoro settings
    zh_voice = os.environ.get("TTS_ZH_VOICE", "zf_001")
    en_voice = os.environ.get("TTS_EN_VOICE", "af_heart")
    speed = float(os.environ.get("TTS_SPEED", "1.0"))

    # Gemini settings (only used when backend=gemini)
    model = os.environ.get("TTS_MODEL", "gemini-2.5-flash-preview-tts")
    voice = os.environ.get("TTS_VOICE", "Erinome")
    api_key = os.environ.get("GOOGLE_API_KEY", "")

    default_concurrency = "3" if backend == "kokoro" else "5"
    concurrency = int(os.environ.get("TTS_CONCURRENCY", default_concurrency))

    epub_path = select_epub(input_dir)
    if epub_path is None:
        sys.exit(0)

    console.print(f"\n[dim]Parsing {epub_path.name}...[/dim]")
    book = parse_epub(epub_path)

    # Build engine — Kokoro pipeline dict or Gemini client
    if backend == "kokoro":
        console.print("[dim]Loading Kokoro models...[/dim]")
        engine = create_pipelines()
    else:
        if not api_key:
            console.print("[red]GOOGLE_API_KEY is not set (required for backend=gemini)[/red]")
            sys.exit(1)
        engine = create_client(api_key)

    if test_mode:
        _run_test(book, engine, zh_voice, en_voice, speed, model, voice, fmt, output_dir)
        return

    from_chapter = select_start_chapter(book)
    chapters = [ch for ch in book.chapters if ch.index >= from_chapter]

    if not confirm_conversion(book, output_dir, fmt, from_chapter):
        console.print("Cancelled.")
        sys.exit(0)

    skipped = [
        ch for ch in chapters
        if make_output_path(output_dir, book.title, ch.index, ch.title, fmt).exists()
    ]
    pending = [ch for ch in chapters if ch not in skipped]

    if skipped:
        console.print(f"[dim]Skipping {len(skipped)} already exported chapter(s).[/dim]")

    failures: list[tuple[Chapter, Exception]] = []

    with make_progress() as progress:
        task = progress.add_task("Converting...", total=len(pending))

        with ThreadPoolExecutor(max_workers=concurrency) as executor:
            futures = {
                executor.submit(
                    _convert_chapter,
                    ch, engine, zh_voice, en_voice, speed, model, voice, fmt, output_dir, book.title,
                ): ch
                for ch in pending
            }
            for future in as_completed(futures):
                ch = futures[future]
                try:
                    future.result()
                    progress.update(task, description=f"[green]✓[/green] {ch.index:02d} {ch.title[:45]}")
                except Exception as exc:
                    failures.append((ch, exc))
                    progress.update(task, description=f"[red]✗[/red] {ch.index:02d} {ch.title[:45]}")
                progress.advance(task)

    success = len(pending) - len(failures)
    total_done = success + len(skipped)
    console.print(
        f"\n[green]Done![/green] {total_done}/{len(chapters)} chapters ready in "
        f"[bold]{Path(output_dir) / book.title}/[/bold]"
        + (f" ({len(skipped)} skipped, {success} new)" if skipped else "")
    )
    if failures:
        console.print(f"\n[red]{len(failures)} chapter(s) failed:[/red]")
        for ch, exc in sorted(failures, key=lambda x: x[0].index):
            console.print(f"  [dim]{ch.index:02d}[/dim] {ch.title}: {exc}")


def _convert_chapter(
    chapter: Chapter,
    engine,
    zh_voice: str,
    en_voice: str,
    speed: float,
    model: str,
    voice: str,
    fmt: str,
    output_dir: str,
    book_title: str,
    file_suffix: str = "",
) -> None:
    out_path = make_output_path(output_dir, book_title, chapter.index, chapter.title, fmt)
    if file_suffix:
        out_path = out_path.with_stem(out_path.stem + file_suffix)
    cache_dir = out_path.parent / ".cache" / f"{chapter.index:02d}{file_suffix}"
    audio = text_to_speech(
        engine, chapter.text,
        zh_voice=zh_voice, en_voice=en_voice, speed=speed,
        model=model, voice=voice,
        fmt=fmt, chunk_cache_dir=cache_dir,
    )
    save_audio(out_path, audio)
    if cache_dir.exists():
        shutil.rmtree(cache_dir)


def _run_test(book, engine, zh_voice, en_voice, speed, model, voice, fmt, output_dir) -> None:
    test_chapters = book.chapters[:2]
    console.print(
        f"\n[yellow]Test mode[/yellow] — first {_TEST_CHARS} chars of "
        f"{len(test_chapters)} chapters in parallel"
    )
    for ch in test_chapters:
        console.print(f"  [dim]{ch.index:02d} {ch.title}[/dim]")
    console.print()

    from dataclasses import replace
    stub_chapters = [replace(ch, text=ch.text[:_TEST_CHARS]) for ch in test_chapters]

    failures: list[tuple[Chapter, Exception]] = []

    active_voice = zh_voice if isinstance(engine, dict) else voice

    with make_progress() as progress:
        task = progress.add_task("Testing...", total=len(stub_chapters))
        with ThreadPoolExecutor(max_workers=len(stub_chapters)) as executor:
            futures = {
                executor.submit(
                    _convert_chapter,
                    ch, engine, zh_voice, en_voice, speed, model, voice, fmt, output_dir, book.title,
                    f"-{active_voice}",
                ): ch
                for ch in stub_chapters
            }
            for future in as_completed(futures):
                ch = futures[future]
                try:
                    future.result()
                    progress.update(task, description=f"[green]✓[/green] {ch.index:02d} {ch.title[:45]}")
                except Exception as exc:
                    failures.append((ch, exc))
                    progress.update(task, description=f"[red]✗[/red] {ch.index:02d} {ch.title[:45]}")
                progress.advance(task)

    if failures:
        console.print(f"\n[red]{len(failures)} chapter(s) failed:[/red]")
        for ch, exc in failures:
            console.print(f"  {ch.index:02d} {ch.title}: {exc}")
    else:
        console.print(f"\n[green]OK[/green] — parallel test passed, files in {Path(output_dir) / book.title}/")


if __name__ == "__main__":
    main()
