"""Academic PDF extraction, section detection and quality admission."""
from __future__ import annotations

import logging
import re
from collections import Counter
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from .chunking import CharacterChunker

logger = logging.getLogger(__name__)


class DocumentQuality(BaseModel):
    """Extraction quality and indexing coverage for a single source PDF."""

    status: Literal["ready", "review", "unusable"]
    issues: list[str]
    configured_source_trust: float | None
    total_pages: int
    extracted_pages: int
    reference_pages_removed: int
    suspect_text_pages: list[int]
    pages_without_usable_text: list[int]
    pages_with_chunks: int
    eligible_chunks: int


    def rejection_message(self, filename: str) -> str:
        if "encrypted" in self.issues:
            reason = "This PDF is password-protected. Upload an unlocked copy."
        elif "open_timeout" in self.issues:
            reason = "Opening the PDF took too long. Export a new copy or split it into smaller files."
        elif "open_failed" in self.issues:
            reason = "The file could not be opened as a PDF. Export it again and retry."
        elif "suspect_encoding" in self.issues:
            reason = "The extracted text is unreadable. Re-export the PDF with embedded fonts or run OCR."
        else:
            reason = "No usable passages were found. Upload a PDF with readable body text or run OCR on scanned pages."
        return f"{filename}: {reason}"


class UnusablePDFError(ValueError):
    """The PDF failed quality admission before any content was stored."""


class PDFIngestionLimitError(ValueError):
    """Raised when a PDF would exceed the configured ingestion work limit."""


class ExtractedPage(BaseModel):
    """One page of cleaned text and its encoding-artifact score."""

    model_config = ConfigDict(frozen=True)

    page_number: int
    text: str
    corruption_score: float


class PdfExtraction(BaseModel):
    """Pages and metadata produced by extraction."""

    model_config = ConfigDict(frozen=True)

    pages: list[ExtractedPage]
    toc_map: dict[int, tuple[str | None, str | None]]
    total_pages: int
    missing_pages: list[int] = Field(default_factory=list)
    suspect_pages: list[int] = Field(default_factory=list)
    reference_pages_removed: int = 0
    error: str | None = None


class PreparedPDF(BaseModel):
    """The extraction and admission decision shared by inspection and ingestion."""

    model_config = ConfigDict(frozen=True)
    extraction: PdfExtraction
    chunks: list[tuple[int, str | None, str | None, str]]
    quality: DocumentQuality


# pre-building regular expressions
_MD_HEADING_RE = re.compile(r"^#{1,6}\s+.+")
_NUMBERED_HEADING_RE = re.compile(r"^\d+(?:\.\d+)*\.?\s+(.+)$")
_ALL_CAPS_HEADING_RE = re.compile(r"^[A-Z][A-Z\s\-]{3,80}$")
_TITLE_CASE_HEADING_RE = re.compile(r"^[A-Z][A-Za-z0-9\s\-]{3,80}:?$")
_CHAPTER_HEADING_RE = re.compile(
    r"^(?i:chapter|part)\s+(?:\d+|[IVXLCDM]+|ivxlcdm+|[A-Z][a-zA-Z]*)"
    r"\s*[:\.\-,]?\s*(?:[A-Z].*)?$"
)
_CHAPTER_OPENER_RE = re.compile(r"^(\d{1,2})\s+([A-Z][\w'’:,()\-\u2003\s]{9,149})$")


def _looks_like_chapter_opener(line: str) -> str | None:
    """Return the chapter title if *line* is a ``N Title`` chapter opener."""
    stripped = line.strip()
    if len(stripped) > 150:
        return None
    match = _CHAPTER_OPENER_RE.match(stripped)
    if not match:
        return None
    title = match.group(2).strip()
    words = [w for w in title.split() if w]
    if len(words) < 3 or title.endswith((".", ",", ";", "!", "?")):
        return None
    leading = words[:6]
    capitalised = sum(1 for w in leading if w[0].isupper() or w[0].isdigit())
    if capitalised < max(3, len(leading) - 1):
        return None
    return title[:90]


def _looks_like_numbered_heading(stripped: str) -> bool:
    """Conservatively match numbered *section* headings like ``3.2 Methodology``.

    A naive "starts with digits" pattern also matches enumerated list items
    and diagnostic criteria — e.g. a DSM-style criterion such as ``"1.
    Stereotyped or repetitive motor movements, use of objects, or speech"``
    — which are prose, not headings. Real section headings are short,
    title-like phrases that don't trail off mid-sentence, so we require:

    - the text after the number starts with a capital letter,
    - it's short (<= 70 chars, <= 10 words), and
    - it doesn't end in sentence/list punctuation (``.``, ``,``, ``;`` etc.),
      which enumerated prose almost always does (or would, if not truncated
      at a paragraph boundary).
    """
    match = _NUMBERED_HEADING_RE.match(stripped)
    if not match:
        return False
    title = match.group(1).strip()
    if not title or not title[0].isupper():
        return False
    if len(title) > 70 or len(title.split()) > 10:
        return False
    if title.endswith((".", ",", ";", ":", "!", "?")):
        return False
    return True


def _is_heading(line: str) -> bool:
    """Return True when *line* looks like a document section heading.

    Recognises:
    - Markdown headings:         ``## Introduction``
    - Mixed-case initial-cap:    ``Introduction to Clinical Methods``
    - Numbered sections:         ``3.2 Methodology`` / ``2.1.3. Statistical Analysis``
    - All-caps headings:         ``RESULTS AND DISCUSSION``
    - Headings with trailing #:  ``## Overview ##``
    """
    stripped = line.strip()
    if not stripped or len(stripped) > 120:
        return False
    if _MD_HEADING_RE.match(stripped):
        return True
    if _looks_like_numbered_heading(stripped):
        return True
    if _ALL_CAPS_HEADING_RE.match(stripped) and re.search(r"[A-Z]{2,}", stripped):
        return True
    if _TITLE_CASE_HEADING_RE.match(stripped):
        return True
    return False


def _heading_level(text: str) -> int:
    """Rough structural level: 1 for chapter/part/ALL-CAPS, 2 otherwise."""
    stripped = text.strip()
    if _CHAPTER_HEADING_RE.match(stripped):
        return 1
    if re.match(r"^#{1,2}\s+", stripped):
        return 1
    if _ALL_CAPS_HEADING_RE.match(stripped) and re.search(r"[A-Z]{2,}", stripped):
        return 1
    return 2


class PDFIngestor:
    def __init__(self, documents_dir: str | Path = ".", *, chunker=None, max_chunks: int = 10000):
        if max_chunks < 1:
            raise ValueError("max_chunks must be positive")
        self._documents_dir = Path(documents_dir)
        self._chunker = chunker or CharacterChunker()
        self._max_chunks = max_chunks
        self._trust_tiers = self._load_trust_tiers()

    def ingest(self, path: str | Path, raw_bytes: bytes | None = None) -> PreparedPDF:
        prepared = self.prepare_pdf(Path(path), raw_bytes)
        if prepared.quality.status == "unusable":
            raise UnusablePDFError(prepared.quality.rejection_message(Path(path).name))
        return prepared


    def _load_trust_tiers(self) -> dict[str, float]:
        csv_path = self._documents_dir / "trust_tiers.csv"
        if not csv_path.exists():
            return {}
        tiers: dict[str, float] = {}
        try:
            import csv
            with csv_path.open("r", encoding="utf-8") as f:
                reader = csv.reader(f)
                next(reader, None)  # skip header
                for row in reader:
                    if len(row) >= 2:
                        name = row[0].strip().strip('"')
                        try:
                            tiers[name] = float(row[1].strip())
                        except ValueError:
                            pass
        except Exception as exc:
            logger.warning("Failed to load trust_tiers.csv: %s", exc)
        return tiers


    def trust_tier_for(self, file_name: str) -> float:
        return self._trust_tiers.get(file_name, 1.0)


    _FRONTMATTER_TITLE_RE = re.compile(
        r"^\s*(?:cover|title|copyright|dedication|epigraph|table\s+of\s+contents|"
        r"contents|list\s+of\s+(?:figures|tables|illustrations)|foreword|preface|"
        r"acknowledgements?|acknowledgments?|about\s+the\s+author|"
        r"half[\s\-]?title|series\s+title|publisher[s']?\s+note|"
        r"penguin\s+press|back\s+(?:matter|cover)|index|"
        r"library\s+of\s+congress|cataloging.in.publication|"
        r"isbn|issn|doi:|printed\s+in|first\s+published|"
        r"all\s+rights\s+reserved|no\s+part\s+of\s+this)"
        r"[\s\S]{0,40}$",  # allow trailing chars (e.g. "Preface to the 2nd ed")
        re.IGNORECASE,
    )


    @classmethod
    def _is_frontmatter_section(cls, chapter_title: str | None, section_title: str | None) -> bool:
        """Return True when this chunk belongs to boilerplate front/back matter."""
        for label in (chapter_title, section_title):
            if label and cls._FRONTMATTER_TITLE_RE.match(label):
                return True
        return False


    @staticmethod
    def _is_readable_text(
        text: str,
        min_printable_ratio: float = 0.85,
        min_word_ratio: float = 0.15,
        min_length: int = 100,
    ) -> bool:
        if not text or len(text.strip()) < min_length:
            return False
        printable = sum(1 for ch in text if ch.isprintable() or ch in ("\n", "\r", "\t"))
        if (printable / len(text)) < min_printable_ratio:
            return False
        tokens = text.split()
        if not tokens:
            return False
        word_like = sum(1 for t in tokens if re.search(r"[A-Za-z]{2,}", t))
        return (word_like / len(tokens)) >= min_word_ratio


    @classmethod
    def _clean_extracted_text(cls, text: str) -> str:
        """Normalise text extracted from PyMuPDF."""
        if not text:
            return ""

        ligatures = {
            "\ufb00": "ff", "\ufb01": "fi", "\ufb02": "fl",
            "\ufb03": "ffi", "\ufb04": "ffl", "\ufb05": "st",
            "\ufb06": "st", "\u00ad": "",
            "\u2018": "'", "\u201c": '"', "\u201d": '"', "\u2013": "-", "\u2014": "-",
            "\xa0": " ",
        }
        for char, replacement in ligatures.items():
            text = text.replace(char, replacement)

        text = re.sub(r"(\w+)-\n(\w+)", r"\1\2", text)

        _builtin: dict[str, str] = {
            "becomc": "become", "complaincd": "complained", "oricnted": "oriented",
            "aff.aics": "affairs", "imporrant": "important", "sc:íenc:e": "science",
            "posirívist": "positivist", "lronícally": "ironically", "Pfeface": "Preface",
        }
        for bad_word, fix in _builtin.items():
            text = text.replace(bad_word, fix)

        lines = [line.rstrip() for line in text.splitlines()]
        filtered_lines: list[str] = []
        for i, line in enumerate(lines):
            stripped = line.strip()
            if (i == 0 or i >= len(lines) - 2) and (
                re.match(r"^(page\s+)?\d+$", stripped, re.IGNORECASE)
                or re.match(r"^[ivxlcdm]+$", stripped, re.IGNORECASE)
            ):
                continue
            filtered_lines.append(line)

        cleaned: list[str] = []
        blank_run = 0
        for line in filtered_lines:
            if line.strip() == "":
                blank_run += 1
                if blank_run <= 2:
                    cleaned.append("")
            else:
                blank_run = 0
                cleaned.append(line)

        return "\n".join(cleaned).strip()


    _GARBLED_TOC_RE = re.compile(
        r"""
        ^\d+(?:\.\d+)*$                          # purely numeric: "3", "3.2", "0.1"
        | ^page_?[\divxlcdm]+$                   # page_108, page_xiv, pagexiv
        | ^p\.?\s*[\divxlcdm]+$                  # p.12, p.xiv
        | nlreader\.dll                          # nlReader.dll@BookID=…
        | @bookid=                               # URL-style PDF reader refs
        | ^[ivxlcdm]+$                           # roman numerals only
        | ^\s*$                                  # blank
        """,
        re.IGNORECASE | re.VERBOSE,
    )


    @classmethod
    def _is_valid_toc_title(cls, title: str) -> bool:
        t = title.strip()
        if len(t) < 3:
            return False
        if cls._GARBLED_TOC_RE.search(t):
            return False
        if not re.search(r"[A-Za-z]", t):
            return False
        return True


    @classmethod
    def _text_toc_map(cls, doc: Any, total_pages: int) -> dict[int, tuple[str | None, str | None]]:
        """Recover printed contents only with a corroborated physical-page offset."""
        from collections import Counter
        contents, offsets = [], Counter()
        for physical in range(1, min(total_pages, 70) + 1):
            page_text = doc[physical - 1].get_text("text")
            if len(re.findall(r"(?im)^\s*CHAPTER\s+\d+", page_text)) >= 3:
                contents.append(page_text)
                continue
            for number in re.findall(r"(?m)^\s*(\d{1,3})\s*$", page_text):
                printed = int(number)
                if 1 <= printed <= total_pages:
                    offsets[physical - printed] += 1
        if not contents or not offsets:
            return {}
        offset, support = offsets.most_common(1)[0]
        if support < 5:
            return {}
        entries = []
        contents_text = "\n".join(contents)
        for match in re.finditer(r"(?is)CHAPTER\s+(\d{1,2})\.\s*(.*?)(?=CHAPTER\s+\d|$)", contents_text):
            lines = [line.strip() for line in match[2].splitlines() if line.strip()]
            numbers = [int(line) for line in lines if re.fullmatch(r"\d{1,3}", line)]
            if not numbers:
                continue
            title_lines = []
            for line in lines:
                if re.fullmatch(r"\d+", line):
                    break
                title_lines.append(line)
            title = " ".join(title_lines)
            start = numbers[0] + offset
            if title and 1 <= start <= total_pages:
                entries.append((start, f"Chapter {match[1]}. {title[:110]}"))
        if len(entries) < 3:
            return {}
        entries.sort()
        result = {}
        for index, (start, chapter) in enumerate(entries):
            end = entries[index + 1][0] - 1 if index + 1 < len(entries) else total_pages
            for page in range(start, end + 1):
                result[page] = (chapter, None)
        return result


    @classmethod
    def _build_toc_map(
        cls, doc: Any, total_pages: int, filename: str
    ) -> dict[int, tuple[str | None, str | None]]:
        """Build a page -> (chapter, section) map from an already-open document.

        Two front-matter-specific safeguards, on top of the basic level-1/
        level-2 span logic:

        1. A front-matter-titled level-1 bookmark (e.g. "Cover") is always
           capped to its own start page rather than extending to whatever
           the next TOC entry (or, lacking one, `total_pages`) happens to
           be — otherwise it silently "owns" pages that belong to real
           content, up to and including the rest of the book.
        2. After a front-matter entry is processed, `current_chap`/
           `current_sec` are reset to None so later entries with no title of
           their own don't keep inheriting "Cover" (or similar) forever.
        """
        toc_map: dict[int, tuple[str | None, str | None]] = {}
        try:
            toc = doc.get_toc()
            if not toc:
                return cls._text_toc_map(doc, total_pages)
            valid_toc = [
                item for item in toc
                if len(item) >= 3 and isinstance(item[2], int) and item[2] >= 1
            ]
            valid_toc.sort(key=lambda item: item[2])

            current_chap: str | None = None
            current_sec: str | None = None
            for i, item in enumerate(valid_toc):
                level, raw_title = item[0], item[1].strip()
                start_page = item[2]
                title: str | None = raw_title if cls._is_valid_toc_title(raw_title) else None
                if title is None and 1 <= start_page <= total_pages:
                    page_text = doc[start_page - 1].get_text("text")
                    headings = re.findall(r"(?im)^\s*((?:chapter|part)\s+\d+[^\n]{0,120})", page_text)
                    if len(headings) == 1:
                        title = headings[0].strip()
                is_frontmatter = bool(title and cls._FRONTMATTER_TITLE_RE.match(title))

                if level == 1:
                    if title:
                        current_chap = title
                    current_sec = None
                elif level >= 2 and title:
                    current_sec = title

                if is_frontmatter:
                    # Front matter (cover, copyright, dedication, ...) is
                    # realistically a single page — never let it extend into
                    # the next entry's span or, lacking one, the rest of the
                    # book.
                    end_page = start_page
                else:
                    end_page = (
                        valid_toc[i + 1][2] - 1 if i + 1 < len(valid_toc) else total_pages
                    )

                for p in range(start_page, max(start_page, end_page) + 1):
                    if is_frontmatter:
                        # Front-matter pages (cover, copyright, ...) carry no
                        # useful chapter context — leave them untagged rather
                        # than letting "Cover" leak into chunk metadata.
                        toc_map.setdefault(p, (None, None))
                    elif p not in toc_map or level >= 2:
                        toc_map[p] = (current_chap, current_sec)

                if is_frontmatter:
                    current_chap = None
                    current_sec = None
        except Exception as exc:
            # WARNING (not DEBUG): if TOC extraction is silently failing
            # across a corpus, operators should see it without turning on
            # debug logging.
            logger.warning("Could not extract TOC map for %s: %s", filename, exc)
        return toc_map


    @classmethod
    def _run_with_timeout(cls, fn: Any, *args: Any, timeout: int = 30) -> Any:
        import concurrent.futures
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(fn, *args)
            try:
                return future.result(timeout=timeout)
            except concurrent.futures.TimeoutError:
                raise TimeoutError(f"PDF extraction timed out after {timeout}s")


    _FOOTNOTE_MARKER_RE = re.compile(
        r"^\s*(?:"
        r"\d{1,3}[\.\)]"          # "1."  "12)"
        r"|\[\d+\]"               # "[3]"
        r"|[A-Z][a-zA-Zé\-\']{1,25},\s+[A-Z]"  # "Beck, A" / "De Rubeis, R"
        r")"
    )


    _REF_HEADING_RE = re.compile(
        r"^\s*(?:\d{1,4}[\s\u2003]+)?"  # optional leading running-header page no.
        r"(?:notes\s+and\s+)?(?:references?(?:\s+list)?|bibliography|works\s+cited|notes)"
        r"[\s\.\:]*(?:\d+)?\s*$",
        re.IGNORECASE,
    )


    _RUNNING_HEADER_RE = re.compile(
        r"^\s*(?:\d{1,4}[\s\u2003]+)?[A-Z][A-Z\s\-\u2003]{2,60}?(?:[\s\u2003]+\d{1,4})?\s*$"
    )


    @staticmethod
    def _margin_key(block: dict, height: float, physical: int) -> tuple[str, str, int] | None:
        """Match a short marginal title and a folio advancing with the physical page."""
        if block["bbox"][3] <= height * 0.16:
            edge = "top"
        elif block["bbox"][1] >= height * 0.90:
            edge = "bottom"
        else:
            return None
        lines = block["lines"]
        if len(lines) > 2:
            return None
        text = " ".join("".join(span["text"] for span in line["spans"]) for line in lines)
        text = " ".join(text.split())
        match = re.fullmatch(r"(\d{1,4}) (.{4,90})", text)
        if match:
            folio, title = match.groups()
        else:
            match = re.fullmatch(r"(.{4,90}) (\d{1,4})", text)
            if not match:
                return None
            title, folio = match.groups()
        if not any(c.isalpha() for c in title) or title.casefold() in {"chapter", "part", "section", "table", "figure"}:
            return None
        return edge, title.casefold(), physical - int(folio)


    @classmethod
    def _book_layout(cls, doc: Any) -> tuple[float, set[tuple[str, str, int]]]:
        margins: Counter[tuple[str, str, int]] = Counter()
        size_counts: Counter[float] = Counter()
        for physical, page in enumerate(doc, 1):
            page_margins = set()
            try:
                blocks = page.get_text("dict", flags=0)["blocks"]
            except Exception:
                # The extraction pass logs this page and reports lost coverage.
                continue
            for block in blocks:
                if block.get("type") != 0:  # 0 = text block
                    continue
                key = cls._margin_key(block, page.rect.height, physical)
                if key:
                    page_margins.add(key)
                for line in block.get("lines", []):
                    for span in line.get("spans", []):
                        size = span.get("size", 0.0)
                        if size > 0:
                            size_counts[round(size, 1)] += 1
            margins.update(page_margins)
        body_size = size_counts.most_common(1)[0][0] if size_counts else 12.0
        return body_size, {key for key, pages in margins.items() if pages >= 3}


    @classmethod
    def _is_footnote_block(
        cls,
        block: dict,
        page_height: float,
        body_font_size: float,
    ) -> bool:
        """Return True when *block* is a footnote citation that should be dropped.

        All three conditions must hold:
        1. Spatial   — block top edge (y0) is in the bottom 15% of the page.
        2. Font size — average span size across the block is < 90% of the
                        document body font size.
        3. Marker    — the block's first non-empty line starts with a
                        numeric/bracket/APA footnote marker.

        Any block that fails even one condition is kept untouched.
        """
        bbox = block.get("bbox")  # (x0, y0, x1, y1)
        if not bbox or len(bbox) < 4:
            return False

        y0 = bbox[1]
        if page_height <= 0 or (y0 / page_height) <= 0.85:
            return False

        sizes: list[float] = []
        for line in block.get("lines", []):
            for span in line.get("spans", []):
                s = span.get("size", 0.0)
                if s > 0:
                    sizes.append(s)
        if not sizes:
            return False
        avg_size = sum(sizes) / len(sizes)
        if body_font_size <= 0 or avg_size >= 0.9 * body_font_size:
            return False

        for line in block.get("lines", []):
            line_text = "".join(span.get("text", "") for span in line.get("spans", []))
            if line_text.strip():
                return bool(cls._FOOTNOTE_MARKER_RE.match(line_text))
        return False


    @classmethod
    def _strip_reference_section(cls, pages: list[ExtractedPage], toc_map: dict | None = None) -> list[ExtractedPage]:
        """Remove reference-list sections from an ordered list of pages.

        A reference section is identified by a heading matching
        `_REF_HEADING_RE` (references, bibliography, works cited, notes).
        Everything from that heading through the next heading of *equal or
        higher* structural level is dropped.

        A book-level bibliography can appear as a final chapter heading
        (level 1) while a per-chapter reference list appears as a
        mid-chapter section heading (level 2); both are handled by
        recording the trigger heading's level and resuming output at the
        next heading whose level is <= that trigger level.
        """
        result: list[ExtractedPage] = []
        dropping = False
        trigger_level: int = 2

        previous_chapter = None
        for page in pages:
            chapter, _ = (toc_map or {}).get(page.page_number, (None, None))
            if chapter and chapter != previous_chapter:
                dropping = False
            previous_chapter = chapter
            blocks = re.split(r"\n\s*\n", page.text)
            kept_blocks: list[str] = []

            for block in blocks:
                first_line = block.strip().splitlines()[0].strip() if block.strip() else ""

                if dropping:
                    if cls._REF_HEADING_RE.match(first_line) or cls._RUNNING_HEADER_RE.match(first_line):
                        # The reference heading repeats as a running header on
                        # every page of the section — keep dropping.
                        continue
                    if _is_heading(first_line):
                        level = _heading_level(first_line)
                        if level <= trigger_level:
                            dropping = False
                            kept_blocks.append(block)
                    # else: still inside the reference section — discard
                else:
                    if _is_heading(first_line) and cls._REF_HEADING_RE.match(first_line):
                        trigger_level = _heading_level(first_line)
                        dropping = True
                        # Drop this heading and everything until the next
                        # equal/higher-level heading.
                    else:
                        kept_blocks.append(block)

            rebuilt = "\n\n".join(kept_blocks).strip()
            if rebuilt:
                result.append(
                    ExtractedPage(
                        page_number=page.page_number,
                        text=rebuilt,
                        corruption_score=page.corruption_score,
                    )
                )

        return result


    _CORRUPTION_CHARS_RE = re.compile(
        r"[\ufffd\x00-\x08\x0b\x0c\x0e-\x1f\ue000-\uf8ff]|\(cid:\d+\)"
    )


    @classmethod
    def _corruption_score(cls, text: str) -> float:
        """Fraction of tokens containing a detectable encoding artifact."""
        tokens = text.split()
        if not tokens:
            return 0.0
        return sum(bool(cls._CORRUPTION_CHARS_RE.search(t)) for t in tokens) / len(tokens)


    _CORRUPTION_THRESHOLD: float = 0.08


    _UNRECOVERABLE_CORRUPTION: float = 0.5


    @classmethod
    def _extract_page(
        cls, page: Any, page_index: int, filename: str, body_font_size: float,
        margins: set[tuple[str, str, int]],
    ) -> ExtractedPage | None:
        """Extract, clean, and score one page. Returns None for blank/failed pages."""
        try:
            import pymupdf
            flags = pymupdf.TEXTFLAGS_DICT & ~pymupdf.TEXT_PRESERVE_IMAGES
            page_dict = page.get_text("dict", sort=True, flags=flags)
            page_height = page.rect.height

            kept_text_parts: list[str] = []
            footnotes_dropped = 0
            for block in page_dict.get("blocks", []):
                if block.get("type") != 0:  # non-text (image, etc.) — skip
                    continue
                if margins and cls._margin_key(block, page_height, page_index) in margins:
                    continue
                if cls._is_footnote_block(block, page_height, body_font_size):
                    footnotes_dropped += 1
                    continue
                block_lines = [
                    "".join(span.get("text", "") for span in line.get("spans", []))
                    for line in block.get("lines", [])
                ]
                block_text = "\n".join(block_lines)
                if block_text.strip():
                    kept_text_parts.append(block_text)

            if footnotes_dropped:
                logger.debug(
                    "%s page %d: dropped %d footnote block(s)",
                    filename, page_index, footnotes_dropped,
                )

            raw = "\n\n".join(kept_text_parts)
        except Exception as exc:
            logger.warning(
                "PyMuPDF failed to extract page %d of %s: %s — skipping page",
                page_index, filename, exc,
            )
            return None

        cleaned = cls._clean_extracted_text(raw)
        if not cleaned.strip():
            return None

        score = cls._corruption_score(cleaned)
        if score >= cls._CORRUPTION_THRESHOLD:
            logger.warning(
                "%s page %d: high corruption score %.2f "
                "(cmap/encoding errors likely — content may be garbled)",
                filename, page_index, score,
            )
        return ExtractedPage(page_number=page_index, text=cleaned, corruption_score=score)


    @classmethod
    def _extract_pdf(cls, file_path: Path, raw_bytes: bytes | None = None) -> PdfExtraction:
        """Read bookmarks, identify recurring marginal text, then extract the body."""
        import pymupdf as fitz

        try:
            if raw_bytes is None:
                doc = cls._run_with_timeout(fitz.open, str(file_path), timeout=30)
            else:
                doc = cls._run_with_timeout(lambda: fitz.open(stream=raw_bytes, filetype="pdf"), timeout=30)
        except TimeoutError:
            logger.error("PyMuPDF timed out opening %s — skipping document", file_path.name)
            return PdfExtraction(pages=[], toc_map={}, total_pages=0, error="open_timeout")
        except Exception as exc:
            logger.error("PyMuPDF could not open %s: %s — skipping document", file_path.name, exc)
            return PdfExtraction(pages=[], toc_map={}, total_pages=0, error="open_failed")

        try:
            if not doc.is_pdf:
                return PdfExtraction(pages=[], toc_map={}, total_pages=0, error="open_failed")
            if doc.is_encrypted:
                logger.warning(
                    "%s is encrypted — cannot extract text without a password, skipping",
                    file_path.name,
                )
                return PdfExtraction(pages=[], toc_map={}, total_pages=len(doc), error="encrypted")

            total_pages = len(doc)
            toc_map = cls._build_toc_map(doc, total_pages, file_path.name)

            # Modal body font size, computed once, used as a stable reference
            # for footnote detection on every page.
            body_font_size, margins = cls._book_layout(doc)
            missing_pages = []
            suspect_pages = []

            pages: list[ExtractedPage] = []
            for page_index, page in enumerate(doc, start=1):
                extracted = cls._extract_page(page, page_index, file_path.name, body_font_size, margins)
                if extracted and extracted.corruption_score >= cls._CORRUPTION_THRESHOLD:
                    suspect_pages.append(page_index)
                if extracted and extracted.corruption_score < cls._UNRECOVERABLE_CORRUPTION:
                    pages.append(extracted)
                else:
                    missing_pages.append(page_index)
        finally:
            doc.close()

        extracted_count = len(pages)
        pages_before = len(pages)
        pages = cls._strip_reference_section(pages, toc_map)
        if len(pages) != pages_before:
            logger.debug(
                "%s: reference-section stripping removed %d page(s) of content",
                file_path.name, pages_before - len(pages),
            )

        # TOC-driven pass: some books (e.g. Behave) start their endnotes with
        # an unheaded flood of citation prose, so the text-level heading
        # trigger above never fires. If the TOC maps a page range to a
        # chapter titled Notes/References/Bibliography, drop that range.
        ref_chapter_pages = {
            p
            for p, (chap, _sec) in toc_map.items()
            if chap and cls._REF_HEADING_RE.match(chap.strip())
        }
        if ref_chapter_pages:
            pages_before = len(pages)
            pages = [pg for pg in pages if pg.page_number not in ref_chapter_pages]
            if len(pages) != pages_before:
                logger.debug(
                    "%s: TOC-mapped reference chapter (Notes/References) "
                    "removed %d page(s) of content",
                    file_path.name, pages_before - len(pages),
                )

        logger.info(
            "Extracted %s: %d/%d pages with text, %d total chars",
            file_path.name, len(pages), total_pages, sum(len(p.text) for p in pages),
        )
        return PdfExtraction(pages=pages, toc_map=toc_map, total_pages=total_pages,
                             missing_pages=missing_pages, suspect_pages=suspect_pages,
                             reference_pages_removed=extracted_count - len(pages))


    @staticmethod
    def _extract_sections_with_toc(
        text: str,
        page_number: int | None = None,
        toc_map: dict[int, tuple[str | None, str | None]] | None = None,
        state: dict[str, str | None] | None = None,
    ) -> list[tuple[str | None, str | None, str]]:
        """Split a page's text into (chapter, section, block) tuples.

        Consecutive `\\n\\n`-delimited blocks that belong to the same
        chapter/section are accumulated into a single buffer and flushed as
        one block — either when a real chapter/heading boundary is hit, or
        at the end of the page. This keeps short fragments (e.g. a run of
        one-line DSM-style criteria) together instead of handing each one
        to the chunker individually, where they'd be too short to survive
        `_is_readable_text` on their own.

        When *state* (a ``{"chapter": …, "section": …}`` dict) is supplied,
        chapter/section context detected on this page is written back to it,
        and the caller is expected to pass the same dict for the next page.
        Without this carry-over, every page between two headings would lose
        its metadata — which is most pages, since the embedded TOC is
        garbled or absent in 4 of the 5 corpus books. TOC entries for the
        page (when they exist and are non-None) take precedence.
        """
        # Navigation and contents pages must not set the body's chapter state.
        headings = [line.strip() for line in text.splitlines() if _CHAPTER_HEADING_RE.match(line.strip())]
        if len(headings) >= 3:
            if state is not None:
                state.update(chapter=None, section=None)
            return []
        text = "\n".join("\n" + line + "\n" if _CHAPTER_HEADING_RE.match(line.strip()) else line
                         for line in text.splitlines())
        blocks = [b.strip() for b in re.split(r"\n\s*\n", text) if b.strip()]
        output: list[tuple[str | None, str | None, str]] = []

        current_chapter: str | None = None
        current_section: str | None = None
        if state is not None:
            current_chapter = state.get("chapter")
            current_section = state.get("section")
        if toc_map and page_number and page_number in toc_map:
            toc_chap, toc_sec = toc_map[page_number]
            if toc_chap is not None:
                if toc_chap != current_chapter:
                    current_section = None
                current_chapter = toc_chap
            if toc_sec is not None:
                current_section = toc_sec

        buffer: list[str] = []
        buffer_chapter = current_chapter
        buffer_section = current_section

        def flush() -> None:
            if not buffer:
                return
            merged = "\n\n".join(buffer).strip()
            if merged:
                output.append((buffer_chapter, buffer_section, merged))
            buffer.clear()

        for block in blocks:
            lines = block.split("\n")
            first_line = lines[0].strip()
            body = block

            if _CHAPTER_HEADING_RE.match(first_line):
                flush()
                current_chapter = first_line[:120]
                current_section = None
                buffer_chapter, buffer_section = current_chapter, current_section
                lines = lines[1:]
                if not lines:
                    continue
                body = "\n".join(lines).strip()
                first_line = lines[0].strip() if lines else ""
            elif _looks_like_chapter_opener(first_line):
                opener = _looks_like_chapter_opener(first_line)
                flush()
                current_chapter = opener[:120]
                current_section = None
                buffer_chapter, buffer_section = current_chapter, current_section
                lines = lines[1:]
                if not lines:
                    continue
                body = "\n".join(lines).strip()
                first_line = lines[0].strip() if lines else ""
            elif (
                len(lines) >= 2
                and re.fullmatch(r"\d{1,2}", first_line)
                and _looks_like_chapter_opener(
                    first_line + " " + " ".join(l.strip() for l in lines[1:])
                )
            ):
                # Multi-line opener block: the chapter number sits on its own
                # line and the title spans the following lines, e.g. the
                # Debate book's "1\nCompeting Meta-Models:\nThe Medical
                # Model Versus the Contextual Model". The whole block is the
                # heading — body starts at the next block.
                flush()
                current_chapter = _looks_like_chapter_opener(
                    first_line + " " + " ".join(l.strip() for l in lines[1:])
                )[:120]
                current_section = None
                buffer_chapter, buffer_section = current_chapter, current_section
                continue

            # A wrapped sentence often starts with a capital and continues in lowercase.
            continues_sentence = (
                len(lines) > 1 and lines[1].lstrip()[:1].islower()
                and _TITLE_CASE_HEADING_RE.fullmatch(first_line)
                and not first_line.isupper() and not first_line.endswith(":")
                and any(word.islower() for word in first_line.split()[1:])
            )
            if _is_heading(first_line) and not continues_sentence:
                flush()
                current_section = first_line.lstrip("#").strip()[:120]
                buffer_chapter, buffer_section = current_chapter, current_section
                remainder = "\n".join(lines[1:]).strip() if len(lines) > 1 else ""
                if remainder:
                    buffer.append(remainder)
                continue

            if (current_chapter, current_section) != (buffer_chapter, buffer_section):
                flush()
                buffer_chapter, buffer_section = current_chapter, current_section
            buffer.append(body)

        flush()
        if state is not None:
            state["chapter"] = current_chapter
            state["section"] = current_section
        return output


    def _prepare_chunks(self, file_path: Path, extraction: PdfExtraction) -> list[tuple[int, str | None, str | None, str]]:
        pending_chunks: list[tuple[int, str | None, str | None, str]] = []
        # Chapter/section context detected in-text is carried forward page to
        # page, so pages between two headings keep their metadata.
        section_state: dict[str, str | None] = {"chapter": None, "section": None}
        for page in extraction.pages:
            if not page.text:
                continue
            for chapter_title, section_title, block in self._extract_sections_with_toc(
                page.text, page.page_number, extraction.toc_map, section_state
            ):
                splitter = self._chunker.split_text
                for chunk in splitter(block):
                    if not self._is_readable_text(chunk):
                        continue
                    if self._is_frontmatter_section(chapter_title, section_title):
                        continue
                    pending_chunks.append((page.page_number, chapter_title, section_title, chunk))
                    if len(pending_chunks) > self._max_chunks:
                        raise PDFIngestionLimitError(
                            f"{file_path.name} produces more than {self._max_chunks} chunks"
                        )

        return pending_chunks


    def _assess(self, path: Path, extraction: PdfExtraction, chunks: list[tuple[int, str | None, str | None, str]]) -> DocumentQuality:
        issues = []
        if extraction.error:
            issues.append(extraction.error)
        elif not chunks:
            issues.append("no_indexable_text")
        if extraction.missing_pages and len(extraction.missing_pages) >= 0.10 * extraction.total_pages:
            issues.append("low_text_coverage")
        indexed_pages = len({row[0] for row in chunks})
        if chunks and indexed_pages < len(extraction.pages) / 2:
            issues.append("low_indexable_page_coverage")
        if extraction.suspect_pages:
            issues.append("suspect_encoding")
        return DocumentQuality(
            status="unusable" if not chunks else "review" if issues else "ready",
            issues=issues, total_pages=extraction.total_pages,
            configured_source_trust=self._trust_tiers.get(path.name),
            extracted_pages=len(extraction.pages) + extraction.reference_pages_removed,
            reference_pages_removed=extraction.reference_pages_removed,
            suspect_text_pages=extraction.suspect_pages,
            pages_without_usable_text=extraction.missing_pages,
            pages_with_chunks=indexed_pages, eligible_chunks=len(chunks),
        )


    def prepare_pdf(self, path: str | Path, raw_bytes: bytes | None = None) -> PreparedPDF:
        path = Path(path)
        extraction = self._extract_pdf(path) if raw_bytes is None else self._extract_pdf(path, raw_bytes)
        chunks = self._prepare_chunks(path, extraction)
        return PreparedPDF(extraction=extraction, chunks=chunks,
                           quality=self._assess(path, extraction, chunks))
