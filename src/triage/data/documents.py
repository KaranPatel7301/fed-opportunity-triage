"""Turn attachments (PDF, DOCX, TXT, HTML) into paragraph-addressable text.

Every paragraph gets a stable id like ``pws#p14``. Agents must cite those ids
plus a verbatim quote, which is what lets the grounding check verify claims
without another LLM call.

Ids are stable for the same file and PARSER_VERSION. Bump PARSER_VERSION whenever a change here
can move text between paragraphs: the same id then names a different passage.
"""

from __future__ import annotations

import io
import re
from html import unescape
from pathlib import Path

from pydantic import BaseModel

PARSER_VERSION = "2"  # 2: PDF pages that come out as one block are split at numbered section headings
MIN_PARAGRAPH = 25  # shorter chunks (page numbers, stray headers) are not kept as paragraphs


class Paragraph(BaseModel):
    id: str
    text: str


class Document(BaseModel):
    doc_id: str
    title: str
    paragraphs: list[Paragraph]

    def render(self, start: int = 1, max_paragraphs: int | None = None, max_chars: int = 40_000) -> str:
        """One page of the document, each paragraph prefixed with its id. Never truncates silently:
        if the page stops before the end, the last line says where the next page starts."""
        total = len(self.paragraphs)
        start = max(1, start)
        stop = total if max_paragraphs is None else min(total, start - 1 + max_paragraphs)
        out, used, end = [], 0, start - 1
        for p in self.paragraphs[start - 1 : stop]:
            line = f"[{p.id}] {p.text}"
            if out and used + len(line) > max_chars:
                break
            out.append(line)
            used += len(line)
            end += 1
        head = f"### {self.title} ({self.doc_id}) paragraphs {start}-{end} of {total}"
        tail = [f"[{self.doc_id}#more] next start={end + 1}"] if end < total else []
        return "\n".join([head, *out, *tail])


def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def html_to_text(html: str) -> str:
    html = re.sub(r"(?i)<br\s*/?>|</p>|</li>|</div>|</h\d>", "\n\n", html)
    return unescape(re.sub(r"<[^>]+>", " ", html))


# A numbered section heading at the start of a line: "3.1 Scope.", "3.2 Past Performance",
# "C.4.1 SECURITY:". Multi-level numbers only ("4. Deliverables" looks like a list item), and a
# short capitalized title ending the line or followed by "." or ":", so "2.5 Million records
# per day" at the start of a wrapped line is not a heading.
_TITLE_WORD = r"(?:[A-Z][A-Za-z/&'-]*|of|and|the|for|to|in|on|or|a|an|by|with)"
_HEADING = re.compile(rf"^(?:[A-Z]\.)?\d{{1,2}}(?:\.\d{{1,2}}){{1,4}}\.?\s+[A-Z][A-Za-z/&'-]*"
                      rf"(?:\s+{_TITLE_WORD}){{0,7}}\s*(?:[.:]|$)")
# The line before a heading must end a sentence or clause; otherwise it is a wrapped sentence.
_ENDS_CLAUSE = re.compile(r"[.:;!?][\"')\]]*\s*$")


def split_pdf_page(page: str, min_len: int = MIN_PARAGRAPH) -> str:
    """pypdf ends each visual line with one newline and leaves no blank line between paragraphs,
    so a whole page arrives as one block. For such a page, start a new paragraph at each numbered
    section heading that follows a finished sentence.

    Lines are regrouped, never edited or dropped. A piece too short to stand as a paragraph stays
    with its neighbour, so to_document never discards it. A page that already has blank lines, or
    has no clear heading, comes back unchanged."""
    if re.search(r"\n[ \t]*\n", page.strip()):
        return page  # the reader kept paragraph breaks: leave them
    lines = page.strip().split("\n")
    groups: list[list[str]] = [[]]
    for i, line in enumerate(lines):
        if i and _HEADING.match(line.strip()) and _ENDS_CLAUSE.search(lines[i - 1]):
            groups.append([])
        groups[-1].append(line)
    if len(groups) == 1:
        return page
    kept: list[list[str]] = []
    for g in groups:
        if kept and len(_clean(" ".join(g))) < min_len:
            kept[-1] += g  # short section ("3.4 Travel. None.") joins the one before it
        else:
            kept.append(g)
    if len(kept) > 1 and len(_clean(" ".join(kept[0]))) < min_len:
        kept[1] = kept[0] + kept[1]  # short lead-in joins the section after it
        kept.pop(0)
    return "\n\n".join("\n".join(g) for g in kept)


def extract_text(name: str, data: bytes) -> str:
    suffix = Path(name).suffix.lower()
    if suffix == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(data))
        # pages stay separate paragraphs; within a page, split at section headings if needed
        return "\n\n".join(split_pdf_page(page.extract_text() or "") for page in reader.pages)
    if suffix == ".docx":
        from docx import Document as Docx

        return "\n\n".join(p.text for p in Docx(io.BytesIO(data)).paragraphs)
    text = data.decode("utf-8", errors="replace")
    return html_to_text(text) if suffix in {".html", ".htm"} or "<p" in text[:2000] else text


def to_document(doc_id: str, title: str, text: str, min_len: int = MIN_PARAGRAPH) -> Document:
    chunks = [_clean(c) for c in re.split(r"\n\s*\n", text)]
    chunks = [c for c in chunks if len(c) >= min_len]
    return Document(
        doc_id=doc_id,
        title=title,
        paragraphs=[Paragraph(id=f"{doc_id}#p{i}", text=c) for i, c in enumerate(chunks, 1)],
    )
