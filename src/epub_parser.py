from __future__ import annotations

import zipfile
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from bs4 import BeautifulSoup

_OPF_NS = "http://www.idpf.org/2007/opf"
_NCX_NS = "http://www.daisy.org/z3986/2005/ncx/"
_MIN_CHAPTER_CHARS = 100


@dataclass
class Chapter:
    index: int
    title: str
    text: str


@dataclass
class EpubBook:
    path: Path
    title: str
    author: str
    chapters: list[Chapter] = field(default_factory=list)


def discover_epubs(input_dir: str | Path) -> list[Path]:
    return sorted(Path(input_dir).rglob("*.epub"))


def parse_epub(epub_path: str | Path) -> EpubBook:
    epub_path = Path(epub_path)
    with zipfile.ZipFile(epub_path) as zf:
        opf_path = _find_opf(zf)
        opf_xml = zf.read(opf_path).decode("utf-8")
        opf_dir = str(Path(opf_path).parent)
        if opf_dir == ".":
            opf_dir = ""

        title, author = _parse_metadata(opf_xml)
        spine = _parse_spine(opf_xml, opf_dir)

        ncx_path = _find_ncx(zf, opf_xml, opf_dir)
        ncx_xml = zf.read(ncx_path).decode("utf-8")
        toc_entries = _parse_toc(ncx_xml, opf_dir)

        chapters = _build_chapters(zf, spine, toc_entries)

    return EpubBook(path=epub_path, title=title, author=author, chapters=chapters)


def _find_opf(zf: zipfile.ZipFile) -> str:
    container = zf.read("META-INF/container.xml").decode("utf-8")
    root = ET.fromstring(container)
    for elem in root.iter():
        if elem.tag.endswith("rootfile"):
            return elem.get("full-path")
    raise ValueError("OPF path not found in container.xml")


def _parse_metadata(opf_xml: str) -> tuple[str, str]:
    root = ET.fromstring(opf_xml)
    ns = {"dc": "http://purl.org/dc/elements/1.1/"}

    def _text(tag: str) -> str:
        el = root.find(f".//{{{ns['dc']}}}{tag}")
        return el.text.strip() if el is not None and el.text else ""

    return _text("title"), _text("creator")


def _parse_spine(opf_xml: str, opf_dir: str) -> list[str]:
    root = ET.fromstring(opf_xml)
    ns = {"opf": _OPF_NS}
    items = {
        item.get("id"): item.get("href")
        for item in root.findall(f".//{{{_OPF_NS}}}item")
    }
    spine_refs = root.findall(f".//{{{_OPF_NS}}}itemref")
    paths = []
    for ref in spine_refs:
        href = items.get(ref.get("idref"), "")
        if href:
            paths.append(_join_opf(opf_dir, href))
    return paths


def _find_ncx(zf: zipfile.ZipFile, opf_xml: str, opf_dir: str) -> str:
    root = ET.fromstring(opf_xml)
    for item in root.findall(f".//{{{_OPF_NS}}}item"):
        if item.get("media-type") == "application/x-dtbncx+xml":
            return _join_opf(opf_dir, item.get("href", ""))
    # fallback: look for any .ncx file
    for name in zf.namelist():
        if name.endswith(".ncx"):
            return name
    raise ValueError("NCX file not found")


def _parse_toc(ncx_xml: str, opf_dir: str) -> list[tuple[str, str]]:
    root = ET.fromstring(ncx_xml)
    entries: list[tuple[str, str]] = []
    for nav_point in root.iter(f"{{{_NCX_NS}}}navPoint"):
        label_el = nav_point.find(f"{{{_NCX_NS}}}navLabel/{{{_NCX_NS}}}text")
        content_el = nav_point.find(f"{{{_NCX_NS}}}content")
        if label_el is None or content_el is None:
            continue
        title = (label_el.text or "").strip()
        src = content_el.get("src", "")
        src_file = src.split("#")[0]  # strip fragment identifier
        entries.append((title, _join_opf(opf_dir, src_file)))
    return entries


def _build_chapters(
    zf: zipfile.ZipFile,
    spine: list[str],
    toc_entries: list[tuple[str, str]],
) -> list[Chapter]:
    spine_index = {path: i for i, path in enumerate(spine)}

    # Map each TOC entry to its spine position; drop entries not in spine
    positioned: list[tuple[str, int]] = []
    seen_positions: set[int] = set()
    for title, src_file in toc_entries:
        pos = spine_index.get(src_file)
        if pos is None:
            continue
        if pos in seen_positions:
            continue
        seen_positions.add(pos)
        positioned.append((title, pos))

    chapters: list[Chapter] = []
    chapter_idx = 1
    for i, (title, start_pos) in enumerate(positioned):
        end_pos = positioned[i + 1][1] if i + 1 < len(positioned) else len(spine)
        files = spine[start_pos:end_pos]
        text = _extract_text(zf, files)
        if len(text) < _MIN_CHAPTER_CHARS:
            continue
        chapters.append(Chapter(index=chapter_idx, title=title, text=text))
        chapter_idx += 1

    return chapters


def _extract_text(zf: zipfile.ZipFile, files: list[str]) -> str:
    parts: list[str] = []
    names = set(zf.namelist())
    for path in files:
        if path not in names:
            continue
        raw = zf.read(path).decode("utf-8", errors="replace")
        soup = BeautifulSoup(raw, "html.parser")
        # Drop script, style, and SVG (image-only chapter title pages)
        for tag in soup(["script", "style", "svg"]):
            tag.decompose()
        text = soup.get_text(separator="\n", strip=True)
        if text:
            parts.append(text)
    return "\n\n".join(parts)


def _join_opf(opf_dir: str, href: str) -> str:
    if not opf_dir:
        return href
    return f"{opf_dir}/{href}"
