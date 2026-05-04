import zipfile
import io
from pathlib import Path

import pytest

from src.epub_parser import (
    discover_epubs,
    parse_epub,
    _parse_spine,
    _parse_toc,
    _extract_text,
    _join_opf,
)

INPUT_DIR = Path(__file__).parent.parent / "input"
HARARI = INPUT_DIR / "哈拉瑞/連結/連結 - 哈拉瑞.epub"
MINDSET = INPUT_DIR / "卡蘿．杜維克博士/心態致勝：全新成功心理學/心態致勝：全新成功心理學 - 卡蘿．杜維克博士.epub"


# --- discover_epubs ---

def test_discover_epubs_finds_all_books():
    epubs = discover_epubs(INPUT_DIR)
    assert len(epubs) >= 1
    assert all(p.suffix == ".epub" for p in epubs)


# --- _parse_spine ---

MINIMAL_OPF = """\
<package xmlns="http://www.idpf.org/2007/opf">
  <manifest>
    <item id="a" href="Text/ch1.xhtml" media-type="application/xhtml+xml"/>
    <item id="b" href="Text/ch2.xhtml" media-type="application/xhtml+xml"/>
    <item id="c" href="Images/cover.jpg" media-type="image/jpeg"/>
  </manifest>
  <spine>
    <itemref idref="a"/>
    <itemref idref="b"/>
  </spine>
</package>"""

def test_parse_spine_order():
    spine = _parse_spine(MINIMAL_OPF, "OEBPS")
    assert spine == ["OEBPS/Text/ch1.xhtml", "OEBPS/Text/ch2.xhtml"]

def test_parse_spine_no_opf_dir():
    spine = _parse_spine(MINIMAL_OPF, "")
    assert spine == ["Text/ch1.xhtml", "Text/ch2.xhtml"]


# --- _parse_toc ---

MINIMAL_NCX = """\
<?xml version="1.0" encoding="UTF-8"?>
<ncx xmlns="http://www.daisy.org/z3986/2005/ncx/">
  <navMap>
    <navPoint id="np1">
      <navLabel><text>Chapter One</text></navLabel>
      <content src="Text/ch1.xhtml"/>
    </navPoint>
    <navPoint id="np2">
      <navLabel><text>Chapter Two</text></navLabel>
      <content src="Text/ch2.xhtml#section1"/>
    </navPoint>
  </navMap>
</ncx>"""

def test_parse_toc_titles_and_files():
    entries = _parse_toc(MINIMAL_NCX, "OEBPS")
    assert len(entries) == 2
    assert entries[0] == ("Chapter One", "OEBPS/Text/ch1.xhtml")

def test_parse_toc_strips_fragment():
    entries = _parse_toc(MINIMAL_NCX, "OEBPS")
    assert entries[1] == ("Chapter Two", "OEBPS/Text/ch2.xhtml")


# --- _extract_text ---

XHTML_WITH_TEXT = b"""\
<html>
<body>
<h1>Hello</h1>
<p>This is paragraph one.</p>
<p>This is paragraph two.</p>
<svg><image href="img.jpg"/></svg>
</body>
</html>"""

XHTML_SVG_ONLY = b"""\
<html>
<body>
<svg><image href="cover.jpg"/></svg>
</body>
</html>"""

def _make_zip(files: dict[str, bytes]) -> zipfile.ZipFile:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for name, data in files.items():
            zf.writestr(name, data)
    buf.seek(0)
    return zipfile.ZipFile(buf)

def test_extract_text_gets_paragraphs():
    zf = _make_zip({"OEBPS/Text/ch1.xhtml": XHTML_WITH_TEXT})
    text = _extract_text(zf, ["OEBPS/Text/ch1.xhtml"])
    assert "paragraph one" in text
    assert "paragraph two" in text

def test_extract_text_strips_svg():
    zf = _make_zip({"OEBPS/Text/ch1.xhtml": XHTML_WITH_TEXT})
    text = _extract_text(zf, ["OEBPS/Text/ch1.xhtml"])
    assert "image" not in text.lower() or "img.jpg" not in text

def test_extract_text_svg_only_returns_empty():
    zf = _make_zip({"OEBPS/Text/cover.xhtml": XHTML_SVG_ONLY})
    text = _extract_text(zf, ["OEBPS/Text/cover.xhtml"])
    assert text.strip() == ""

def test_extract_text_missing_file_skipped():
    zf = _make_zip({"OEBPS/Text/ch1.xhtml": XHTML_WITH_TEXT})
    text = _extract_text(zf, ["OEBPS/Text/ch1.xhtml", "OEBPS/Text/missing.xhtml"])
    assert "paragraph one" in text


# --- Integration: parse real EPUBs ---

@pytest.mark.skipif(not HARARI.exists(), reason="Harari EPUB not present")
def test_parse_harari_chapters():
    book = parse_epub(HARARI)
    assert book.title == "連結"
    assert len(book.chapters) >= 10
    ch1 = book.chapters[0]
    assert len(ch1.text) > 500
    assert ch1.index == 1

@pytest.mark.skipif(not MINDSET.exists(), reason="Mindset EPUB not present")
def test_parse_mindset_chapters():
    book = parse_epub(MINDSET)
    assert "心態" in book.title
    assert len(book.chapters) >= 8
    # Chapter text should contain actual Chinese prose
    assert any("心態" in ch.text or "心智" in ch.text for ch in book.chapters)

@pytest.mark.skipif(not MINDSET.exists(), reason="Mindset EPUB not present")
def test_mindset_no_short_chapters():
    book = parse_epub(MINDSET)
    for ch in book.chapters:
        assert len(ch.text) >= 100, f"Chapter '{ch.title}' is too short"
