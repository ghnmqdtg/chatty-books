from __future__ import annotations

from pathlib import Path

from rich.console import Console
from rich.table import Table
from rich.prompt import Prompt, Confirm
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TaskProgressColumn

from src.epub_parser import EpubBook, discover_epubs, parse_epub

console = Console()


def select_epub(input_dir: str | Path) -> Path | None:
    epubs = discover_epubs(input_dir)
    if not epubs:
        console.print(f"[yellow]No EPUB files found in {input_dir}[/yellow]")
        return None

    table = Table(title="Available Books", show_lines=True)
    table.add_column("#", style="bold cyan", width=4)
    table.add_column("Title / File", style="white")
    table.add_column("Author / Path", style="dim")

    for i, path in enumerate(epubs, start=1):
        try:
            book = parse_epub(path)
            table.add_row(str(i), book.title or path.stem, book.author or str(path.parent.name))
        except Exception:
            table.add_row(str(i), path.stem, str(path.parent.name))

    console.print(table)

    choice = Prompt.ask(
        "Select a book",
        choices=[str(i) for i in range(1, len(epubs) + 1)],
    )
    return epubs[int(choice) - 1]


def select_start_chapter(book: EpubBook) -> int:
    table = Table(title=f"{book.title} — Chapters", show_lines=False, box=None)
    table.add_column("#", style="bold cyan", width=4)
    table.add_column("Title", style="white")

    for ch in book.chapters:
        table.add_row(str(ch.index), ch.title)

    console.print(table)

    choice = Prompt.ask(
        "Start from chapter",
        default="1",
        choices=[str(ch.index) for ch in book.chapters],
        show_choices=False,
    )
    return int(choice)


def confirm_conversion(book: EpubBook, output_dir: str | Path, fmt: str, from_chapter: int = 1) -> bool:
    remaining = [ch for ch in book.chapters if ch.index >= from_chapter]
    console.print(f"\n[bold]Book:[/bold] {book.title}")
    console.print(f"[bold]Author:[/bold] {book.author}")
    if from_chapter > 1:
        console.print(f"[bold]Chapters:[/bold] {len(remaining)} of {len(book.chapters)} (from ch.{from_chapter})")
    else:
        console.print(f"[bold]Chapters:[/bold] {len(book.chapters)}")
    console.print(f"[bold]Output:[/bold] {Path(output_dir) / book.title}/")
    console.print(f"[bold]Format:[/bold] {fmt.upper()}\n")
    return Confirm.ask("Start conversion?")


def make_progress() -> Progress:
    return Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TaskProgressColumn(),
        console=console,
    )
