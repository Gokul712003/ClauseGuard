"""
ClauseGuard — PDF parsing utilities.

Responsibilities (and nothing else):
- Hash the PDF bytes (cache key for `.clauseguard_cache/<md5>/`).
- Extract text with pdfplumber, one page at a time, preserving page
  boundaries via `[PAGE n]` markers so downstream agents can recover
  `page_number`.
- Handle scanned / image-only pages by emitting a visible sentinel
  (`[PAGE n — SCANNED, TEXT UNAVAILABLE]`) so the pipeline never
  silently drops pages.
- Clean the extracted text: collapse whitespace, strip common running
  headers/footers, and NORMALISE every redaction style to a single
  canonical token `[REDACTED_CLAUSE]`.
- Count redactions, classify the document as STANDALONE / AMENDMENT /
  REDACTED, and do a best-effort title extraction.
- Return a partially-filled `DocumentMetadata` (the CLI fills in
  `contract_type` and `party_perspective` from flags / auto-detect)
  together with the cleaned text.

No LLM calls. No side effects other than reading the PDF from disk.
"""

from __future__ import annotations

import hashlib
import re
import sys
from pathlib import Path
from typing import Iterable

import pdfplumber

from clauseguard.models.schemas import (
    ContractType,
    DocumentMetadata,
    DocumentType,
)


# ---------------------------------------------------------------------------
# Module-level constants
# ---------------------------------------------------------------------------

# The canonical redaction token every downstream component sees.
REDACTION_TOKEN = "[REDACTED_CLAUSE]"

# Regexes (case-insensitive) that, if found in the first AMENDMENT_SCAN_WORDS
# words of the document, mark the document as an AMENDMENT. Patterns are
# deliberately phrase-level to avoid false positives on contracts that merely
# contain the word "amendment" in a clause header.
AMENDMENT_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\bamendment\s+(?:no\.?|number|#)\s*\d", re.IGNORECASE),
    re.compile(r"\bamendment\s+to\s+(?:the\s+)?(?:agreement|contract)", re.IGNORECASE),
    re.compile(r"\b(?:first|second|third|fourth|fifth)\s+amendment\b", re.IGNORECASE),
    re.compile(r"\bis\s+hereby\s+amended\b", re.IGNORECASE),
    re.compile(r"\bpreviously\s+read\b", re.IGNORECASE),
    re.compile(r"\bamends\s+(?:and\s+restates\s+)?(?:the\s+)?(?:agreement|contract)", re.IGNORECASE),
)
AMENDMENT_SCAN_WORDS = 500

# All the redaction styles we have seen in contract PDFs. Each matches a
# contiguous redaction marker; `clean_text` replaces every match with a
# single `REDACTION_TOKEN` occurrence.
REDACTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\[\s*REDACTED\s*\]", re.IGNORECASE),
    re.compile(r"\[\s*\*{3,}\s*\]"),          # [***]
    re.compile(r"\*{5,}"),                     # ***** (5 or more stars)
    re.compile(r"\[\s*CONFIDENTIAL\s+TREATMENT\s+REQUESTED\s*\]", re.IGNORECASE),
    re.compile(r"\[\s*OMITTED\s*\]", re.IGNORECASE),
    re.compile(r"x{5,}", re.IGNORECASE),       # xxxxx (5 or more)
)

# Heuristic header/footer stripper: a line that is nothing but a page
# number, or "Page N of M", or a short all-caps boilerplate ≤40 chars
# that repeats. We only strip the obvious, deterministic cases.
_PAGE_NUMBER_LINE = re.compile(r"^\s*(?:page\s+)?\d+(?:\s+of\s+\d+)?\s*$", re.IGNORECASE)

# Page boundary marker injected by extract_text(); downstream agents rely
# on this exact format to recover page_number.
_PAGE_MARKER_FMT = "\n\n[PAGE {n}]\n\n"
_SCANNED_PAGE_FMT = "[PAGE {n} — SCANNED, TEXT UNAVAILABLE]"

# MD5 is used only as a cache key (not for cryptographic integrity), so
# readability-of-the-hex-string wins over a stronger digest.
_MD5_CHUNK_BYTES = 1024 * 1024  # 1 MB


# ---------------------------------------------------------------------------
# Hashing
# ---------------------------------------------------------------------------


def compute_md5(path: Path) -> str:
    """Return the hex MD5 of the file at `path`, streaming in 1 MB chunks."""
    h = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(_MD5_CHUNK_BYTES), b""):
            h.update(chunk)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Text extraction
# ---------------------------------------------------------------------------


def extract_text(path: Path) -> tuple[str, int]:
    """
    Extract text from a PDF, preserving page boundaries.

    Returns a tuple ``(text, page_count)`` where `text` is the
    concatenation of every page separated by ``[PAGE n]`` markers.

    Pages for which pdfplumber returns ``None`` or a whitespace-only
    string (scanned / image-only pages) are replaced with a visible
    sentinel so the pipeline cannot silently drop them.
    """
    parts: list[str] = []
    with pdfplumber.open(str(path)) as pdf:
        page_count = len(pdf.pages)
        for idx, page in enumerate(pdf.pages, start=1):
            parts.append(_PAGE_MARKER_FMT.format(n=idx))
            try:
                body = page.extract_text()
            except Exception:  # pdfplumber can raise on malformed pages
                body = None
            if body is None or not body.strip():
                parts.append(_SCANNED_PAGE_FMT.format(n=idx))
            else:
                parts.append(body)
    return "".join(parts), page_count


# ---------------------------------------------------------------------------
# Cleaning
# ---------------------------------------------------------------------------


def _strip_running_lines(text: str) -> str:
    """Drop lines that are clearly just page numbers / page-of-page runs."""
    kept: list[str] = []
    for line in text.splitlines():
        if _PAGE_NUMBER_LINE.match(line):
            continue
        kept.append(line)
    return "\n".join(kept)


def _normalise_whitespace(text: str) -> str:
    """Collapse runs of spaces/tabs and 3+ blank lines down to two."""
    # Tabs and repeated spaces → single space, but preserve newlines.
    text = re.sub(r"[ \t]+", " ", text)
    # Trim trailing spaces on each line.
    text = re.sub(r" +\n", "\n", text)
    # Collapse 3+ consecutive newlines to exactly two (paragraph break).
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _normalise_redactions(text: str) -> str:
    """Replace every known redaction style with the canonical REDACTION_TOKEN."""
    for pat in REDACTION_PATTERNS:
        text = pat.sub(REDACTION_TOKEN, text)
    return text


def clean_text(raw: str) -> str:
    """
    Normalise raw pdfplumber output for downstream agents.

    Steps, in order:
    1. Strip obvious running page-number lines.
    2. Collapse redundant whitespace while preserving paragraph breaks
       and the ``[PAGE n]`` / scanned-page markers.
    3. Replace every redaction style with the canonical
       ``[REDACTED_CLAUSE]`` token so Agent 1 / 2 see a single marker.
    """
    text = _strip_running_lines(raw)
    text = _normalise_whitespace(text)
    text = _normalise_redactions(text)
    return text


# ---------------------------------------------------------------------------
# Redactions / document-type / title
# ---------------------------------------------------------------------------


def count_redactions(text: str) -> int:
    """
    Count redactions in `text`.

    If `text` has already been through `clean_text`, this counts the
    canonical `[REDACTED_CLAUSE]` tokens. Otherwise it falls back to
    summing matches across every known `REDACTION_PATTERNS` entry so
    the function stays usable on raw pdfplumber output.
    """
    if REDACTION_TOKEN in text:
        return text.count(REDACTION_TOKEN)
    return sum(len(pat.findall(text)) for pat in REDACTION_PATTERNS)


def detect_document_type(text: str, redaction_count: int) -> DocumentType:
    """
    Classify the document based on its first AMENDMENT_SCAN_WORDS words
    and the redaction count.

    Order of precedence:
    1. AMENDMENT if any amendment pattern matches the opening of the doc.
    2. REDACTED if `redaction_count > 0`.
    3. STANDALONE otherwise.

    AMENDMENT wins over REDACTED: a redacted amendment is still an
    amendment first and foremost (we want the amendment-warning panel
    to show), and the redaction count still flows into metadata.
    """
    preamble = " ".join(text.split()[:AMENDMENT_SCAN_WORDS])
    for pat in AMENDMENT_PATTERNS:
        if pat.search(preamble):
            return DocumentType.AMENDMENT
    if redaction_count > 0:
        return DocumentType.REDACTED
    return DocumentType.STANDALONE


def _is_plausible_title(line: str) -> bool:
    """Skip marker lines and trivially short strings when hunting for a title."""
    if not line:
        return False
    if line.startswith("[PAGE"):
        return False
    if len(line) < 5:
        return False
    return True


def extract_title(text: str) -> str | None:
    """
    Best-effort title extraction: first non-empty, plausible line up to
    200 chars. Does not guess — returns None if nothing looks like a title.
    """
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if _is_plausible_title(line):
            return line[:200]
    return None


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------


def _word_count(text: str) -> int:
    """Whitespace-tokenised word count (excludes marker lines? no — simpler
    to count everything; markers add <10 tokens and the number is advisory)."""
    return len(text.split())


def parse_pdf(path: str | Path) -> tuple[DocumentMetadata, str]:
    """
    Parse a PDF into partial metadata + cleaned full text.

    The returned `DocumentMetadata` has:
      - `contract_type = ContractType.OTHER` (placeholder; CLI fills in)
      - `party_perspective = ""` (placeholder; CLI fills in)

    Everything else (file hash, page count, word count, document type,
    redaction count, is_amendment, title) is fully populated.
    """
    pdf_path = Path(path).expanduser().resolve()
    if not pdf_path.is_file():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    raw_text, page_count = extract_text(pdf_path)
    cleaned = clean_text(raw_text)
    redactions = count_redactions(cleaned)
    doc_type = detect_document_type(cleaned, redactions)
    title = extract_title(cleaned)
    file_hash = compute_md5(pdf_path)

    metadata = DocumentMetadata(
        file_path=str(pdf_path),
        file_hash_md5=file_hash,
        page_count=page_count,
        word_count=_word_count(cleaned),
        document_type=doc_type,
        contract_type=ContractType.OTHER,
        party_perspective="",
        counterparty=None,
        redaction_count=redactions,
        is_amendment=(doc_type == DocumentType.AMENDMENT),
        title=title,
    )
    return metadata, cleaned


# ---------------------------------------------------------------------------
# CLI entry point for smoke tests
# ---------------------------------------------------------------------------


def _first_n_chars(text: str, n: int = 500) -> str:
    """Return the first `n` characters with trailing ellipsis if truncated."""
    if len(text) <= n:
        return text
    return text[:n].rstrip() + " …"


def _scanned_pages(text: str) -> list[int]:
    """Extract the list of page numbers flagged as scanned in the cleaned text."""
    pages: list[int] = []
    for m in re.finditer(r"\[PAGE (\d+) — SCANNED, TEXT UNAVAILABLE\]", text):
        pages.append(int(m.group(1)))
    return pages


def _print_report(pdf_path: str) -> None:
    metadata, cleaned = parse_pdf(pdf_path)
    scanned = _scanned_pages(cleaned)
    print(metadata.model_dump_json(indent=2))
    print(f"\nscanned_pages: {scanned}")
    print(f"has_canonical_token: {REDACTION_TOKEN in cleaned}")
    print(f"\n--- first 500 chars of cleaned text ---\n{_first_n_chars(cleaned)}")


def _iter_argv_paths(argv: Iterable[str]) -> Iterable[str]:
    """Yield each PDF path from CLI argv, skipping the program name."""
    it = iter(argv)
    next(it, None)
    yield from it


def main(argv: list[str]) -> int:
    paths = list(_iter_argv_paths(argv))
    if not paths:
        print("Usage: python -m clauseguard.utils.pdf_parser <pdf> [<pdf> ...]")
        return 2
    for i, p in enumerate(paths):
        if i > 0:
            print("\n" + "=" * 72 + "\n")
        print(f"# {p}")
        _print_report(p)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
