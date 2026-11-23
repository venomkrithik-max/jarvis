"""Turn files in the notes folder (.md, .txt, .html, .pdf) into Documents with metadata."""

from __future__ import annotations

import logging
import re
from pathlib import Path

from bs4 import BeautifulSoup
from pypdf import PdfReader

from jarvis.ingest.documents import Document

log = logging.getLogger(__name__)

SUPPORTED_SUFFIXES = {".html", ".htm", ".pdf", ".txt", ".md"}
_NOISE_TAGS = ["script", "style", "noscript", "nav", "header", "footer", "form", "aside", "svg"]


def normalize_text(text: str) -> str:
    text = text.replace("\xa0", " ")
    text = re.sub(r"[ \t\f\v]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def load_html(path: Path) -> list[Document]:
    soup = BeautifulSoup(path.read_bytes(), "html.parser")
    title = ""
    if soup.title and soup.title.string:
        title = soup.title.string.strip()
    elif (h1 := soup.find("h1")) is not None:
        title = h1.get_text(" ", strip=True)

    url = ""
    canonical = soup.find("link", rel="canonical")
    og_url = soup.find("meta", property="og:url")
    if canonical and canonical.get("href"):
        url = canonical["href"]
    elif og_url and og_url.get("content"):
        url = og_url["content"]

    for tag in soup(_NOISE_TAGS):
        tag.decompose()
    # Flatten table rows to "cell | cell" lines so tables survive as text.
    for row in soup.find_all("tr"):
        cells = [c.get_text(" ", strip=True) for c in row.find_all(["th", "td"])]
        row.replace_with(soup.new_string(" | ".join(c for c in cells if c) + "\n"))

    body = soup.find("main") or soup.find("article") or soup.body or soup
    text = normalize_text(body.get_text("\n"))
    meta = {"title": title, "url": url} if url else {"title": title}
    return [Document(text=text, metadata=meta)] if text else []


def load_pdf(path: Path) -> list[Document]:
    reader = PdfReader(path)
    title = ""
    if reader.metadata and reader.metadata.title:
        title = str(reader.metadata.title).strip()
    docs = []
    for i, page in enumerate(reader.pages, start=1):
        text = normalize_text(page.extract_text() or "")
        if text:
            docs.append(Document(text=text, metadata={"title": title, "page": i}))
    if not docs:
        log.warning("No extractable text in %s (scanned PDF? OCR is not supported yet)", path)
    return docs


def load_text(path: Path) -> list[Document]:
    from jarvis.rag.privacy import split_front_matter

    # Front matter (`public: true`, `title: ...`) is settings, not note text: don't index it.
    front, body = split_front_matter(path.read_text(encoding="utf-8", errors="replace"))
    text = normalize_text(body)
    first_line = text.splitlines()[0].lstrip("# ").strip() if text else ""
    title = front.get("title") or first_line
    return [Document(text=text, metadata={"title": title})] if text else []


def load_file(path: Path) -> list[Document]:
    suffix = path.suffix.lower()
    if suffix in {".html", ".htm"}:
        return load_html(path)
    if suffix == ".pdf":
        return load_pdf(path)
    if suffix in {".txt", ".md"}:
        return load_text(path)
    raise ValueError(f"Unsupported file type: {path}")
