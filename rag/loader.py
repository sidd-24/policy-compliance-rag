"""
Loads PDFs and splits them into chunks that know where they came from:
document, page and section. That metadata is what the citations show.
"""
import re
from collections import Counter
from io import BytesIO
from pathlib import Path

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_core.documents import Document
from pypdf import PdfReader
from pypdf.errors import PyPdfError

# Numbered headings such as "4. Passwords and Authentication" or "3.2 Access reviews".
# A numbered line that ends like a sentence is a list item, not a heading.
HEADING = re.compile(r"^(\d+(?:\.\d+)*)\.?\s+([A-ZÄÖÜ][^\n]{2,80})(?<![.,;:])$", re.MULTILINE)
PAGE_NUMBER = re.compile(r"^(?:(?:page|seite)\s+)?(\d+)(?:\s*(?:/|of|von)\s*\d+)?$", re.IGNORECASE)

CHUNK_SIZE = 800
CHUNK_OVERLAP = 100


def strip_edges(lines: list[str], repeated: set[str], page_number: int) -> list[str]:
    """
    Removes page numbers and repeated lines, but only from the top and bottom of
    a page: the same text in the middle is content, such as a number in a table.
    """
    def is_furniture(line):
        number = PAGE_NUMBER.match(line)
        # A bare number at the edge can also be a table cell, so it has to be this page's number
        return line in repeated or (number and (line != number[1] or int(line) == page_number))

    start, end = 0, len(lines)
    while start < end and is_furniture(lines[start]):
        start += 1
    while end > start and is_furniture(lines[end - 1]):
        end -= 1
    return lines[start:end]


def read_pages(pdf, name: str) -> tuple[str, list[str]]:
    """
    Returns the document title and the text of each page, without
    page numbers and without headers or footers repeated on every page.
    `pdf` is a path or a file-like object (e.g. a Streamlit upload).
    """
    data = pdf.read() if hasattr(pdf, "read") else Path(pdf).read_bytes()
    try:
        reader = PdfReader(BytesIO(data))
        pages = [[line.strip() for line in page.extract_text().splitlines() if line.strip()] for page in reader.pages]
    except PyPdfError as e:
        raise ValueError(f"{Path(name).name} cannot be read. It may be damaged or password-protected.") from e
    if not any(pages):
        raise ValueError(f"{Path(name).name} contains no text. Scanned documents need OCR first.")

    repeated = set()
    if len(pages) > 1:
        counts = Counter(line for lines in pages for line in set(lines))
        repeated = {line for line, n in counts.items() if n == len(pages)}

    texts = ["\n".join(strip_edges(lines, repeated, n)) for n, lines in enumerate(pages, start=1)]

    title = (reader.metadata.title if reader.metadata and reader.metadata.title else "") or Path(name).stem
    return title, texts


def chunk_document(title: str, pages: list[str], source: str, by_section: bool = True) -> list[Document]:
    """
    Splits a document into chunks with source, title, page and section metadata.

    by_section=True keeps every chunk inside one section and starts it with the
    section heading, so a chunk about "within 14 days" still says it is about
    patching. by_section=False is plain fixed-size chunking, kept to compare
    both in the evaluation.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP, separators=["\n\n", "\n", ". ", " "],
    )
    chunks = []
    section = ""  # carried over to the next page until a new heading appears

    for page_number, text in enumerate(pages, start=1):
        if not text.strip():
            continue
        bounds = [(m.start(), f"{m.group(1)}. {m.group(2)}") for m in HEADING.finditer(text)]
        if not by_section:
            for part in splitter.split_text(text):
                start = max(text.find(part[:50]), 0)
                end = start + len(part)
                before = [name for pos, name in bounds if pos <= start]
                chunk_section = before[-1] if before else section
                # A fixed-size chunk can span several sections; record all of them
                inside = [name for pos, name in bounds if start < pos < end]
                doc = _doc(part, source, title, page_number, chunk_section)
                doc.metadata["sections_covered"] = " | ".join([chunk_section] + inside)
                chunks.append(doc)
            section = bounds[-1][1] if bounds else section
            continue

        # Text before the first heading on this page belongs to the previous section
        blocks = [(0, section)] + bounds
        for i, (start, name) in enumerate(blocks):
            end = blocks[i + 1][0] if i + 1 < len(blocks) else len(text)
            body = text[start:end].strip()
            if name and body.startswith(name):
                body = body[len(name):].strip()
            if not body:
                continue
            for part in splitter.split_text(body):
                content = f"{title} - {name}\n{part}" if name else f"{title}\n{part}"
                chunks.append(_doc(content, source, title, page_number, name))
        section = bounds[-1][1] if bounds else section

    for i, chunk in enumerate(chunks):
        chunk.metadata["chunk_id"] = f"{source}#{i}"
    return chunks


def _doc(content, source, title, page, section):
    return Document(page_content=content, metadata={"source": source, "title": title, "page": page, "section": section})


def load_and_chunk(pdf, name: str | None = None, by_section: bool = True) -> list[Document]:
    """Reads one PDF (path or upload) and returns its chunks."""
    name = name or getattr(pdf, "name", None) or str(pdf)
    title, pages = read_pages(pdf, name)
    return chunk_document(title, pages, Path(name).name, by_section=by_section)
