import tempfile
from pathlib import Path

from src.audio_writer import make_output_path, save_audio, _sanitize


# --- _sanitize ---

def test_sanitize_removes_forbidden_chars():
    assert _sanitize('file:name/with*bad?chars"') == "filenamewithbadchars"

def test_sanitize_keeps_chinese_characters_and_fullwidth_space():
    # Full-width ideographic space (U+3000) is valid in filenames and preserved
    assert _sanitize("第１章　資訊是什麼") == "第１章　資訊是什麼"

def test_sanitize_collapses_whitespace():
    assert _sanitize("hello   world") == "hello world"

def test_sanitize_empty_string_returns_untitled():
    assert _sanitize("") == "untitled"

def test_sanitize_only_forbidden_chars_returns_untitled():
    assert _sanitize("///") == "untitled"


# --- make_output_path ---

def test_make_output_path_format():
    # Full-width space in chapter title is preserved in the filename
    p = make_output_path("output", "連結", 3, "第３章　文件", "wav")
    assert p == Path("output/連結/03-第３章　文件.wav")

def test_make_output_path_two_digit_index():
    p = make_output_path("output", "Book", 1, "Intro", "wav")
    assert p.name == "01-Intro.wav"

def test_make_output_path_strips_unsafe_chars_from_title():
    p = make_output_path("output", "My:Book", 1, "Ch/1", "wav")
    assert ":" not in str(p)
    assert "/" not in p.name


# --- save_audio ---

def test_save_audio_creates_file_and_dirs():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "books" / "ch01.wav"
        save_audio(path, b"AUDIO_DATA")
        assert path.exists()
        assert path.read_bytes() == b"AUDIO_DATA"

def test_save_audio_overwrites_existing():
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "ch01.wav"
        save_audio(path, b"FIRST")
        save_audio(path, b"SECOND")
        assert path.read_bytes() == b"SECOND"
