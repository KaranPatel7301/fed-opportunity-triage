"""Turn attachments (PDF, DOCX, TXT, HTML) into paragraph-addressable text.

Every paragraph gets a stable id like ``pws#p14``. Agents must cite those ids
plus a verbatim quote, which is what lets the grounding check verify claims
without another LLM call.
"""

from __future__ import annotations

import io
import re
from html import unescape
from pathlib import Path

from pydantic import BaseModel


class Paragraph(BaseModel):
    id: str
    text: str


class Document(BaseModel):
    doc_id: str
    title: str
    paragraphs: list[Paragraph]

    def render(self, max_chars: int = 60_000) -> str:
        """Text the model sees: each paragraph prefixed with its id."""
        out, used = [], 0
        for p in self.paragraphs:
            line = f"[{p.id}] {p.text}"
            if used + len(line) > max_chars:
                out.append(f"[{self.doc_id}#truncated] ...")
                break
            out.append(line)
            used += len(line)
        return f"### {self.title} ({self.doc_id})\n" + "\n".join(out)


def _clean(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def html_to_text(html: str) -> str:
    html = re.sub(r"(?i)<br\s*/?>|</p>|</li>|</div>|</h\d>", "\n\n", html)
    return unescape(re.sub(r"<[^>]+>", " ", html))


def extract_text(name: str, data: bytes) -> str:
    suffix = Path(name).suffix.lower()
    if suffix == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(data))
        return "\n\n".join(page.extract_text() or "" for page in reader.pages)
    if suffix == ".docx":
        from docx import Document as Docx

        return "\n\n".join(p.text for p in Docx(io.BytesIO(data)).paragraphs)
    text = data.decode("utf-8", errors="replace")
    return html_to_text(text) if suffix in {".html", ".htm"} or "<p" in text[:2000] else text


def to_document(doc_id: str, title: str, text: str, min_len: int = 25) -> Document:
    chunks = [_clean(c) for c in re.split(r"\n\s*\n", text)]
    chunks = [c for c in chunks if len(c) >= min_len]
    return Document(
        doc_id=doc_id,
        title=title,
        paragraphs=[Paragraph(id=f"{doc_id}#p{i}", text=c) for i, c in enumerate(chunks, 1)],
    )
