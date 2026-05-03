from __future__ import annotations

import re
import unicodedata
from pathlib import Path


def make_output_path(
    output_dir: str | Path,
    book_title: str,
    chapter_index: int,
    chapter_title: str,
    fmt: str,
) -> Path:
    book_folder = Path(output_dir) / _sanitize(book_title)
    filename = f"{chapter_index:02d}-{_sanitize(chapter_title)}.{fmt}"
    return book_folder / filename


def save_audio(path: Path, audio_bytes: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(audio_bytes)


def _sanitize(name: str) -> str:
    # Normalize unicode (e.g. full-width punctuation → standard form)
    name = unicodedata.normalize("NFC", name)
    # Remove characters that are unsafe in filenames across platforms
    name = re.sub(r'[\\/:*?"<>|]', "", name)
    # Collapse ASCII whitespace only — preserve full-width spaces (U+3000) used in Chinese titles
    name = re.sub(r"[ \t\r\n]+", " ", name).strip()
    return name or "untitled"
