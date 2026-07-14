"""
Turns loaded pages into overlapping text chunks suitable for embedding.

Chunking strategy: split on paragraph boundaries first (so we don't cut
sentences awkwardly), then greedily pack paragraphs into ~CHUNK_SIZE
windows with CHUNK_OVERLAP characters of overlap between consecutive
chunks. Each chunk keeps a reference to its source file + page so the
answer pipeline can always cite exactly where information came from.
"""
import re
from config import Config


def _split_paragraphs(text):
    parts = re.split(r"\n\s*\n", text)
    return [p.strip() for p in parts if p.strip()]


def chunk_page_text(text, chunk_size=None, overlap=None):
    chunk_size = chunk_size or Config.CHUNK_SIZE
    overlap = overlap or Config.CHUNK_OVERLAP

    paragraphs = _split_paragraphs(text)
    if not paragraphs:
        return []

    chunks = []
    current = ""
    for para in paragraphs:
        if len(current) + len(para) + 1 <= chunk_size:
            current = f"{current}\n{para}".strip()
        else:
            if current:
                chunks.append(current)
            # start new chunk, carrying overlap tail from previous chunk
            tail = current[-overlap:] if overlap and current else ""
            if len(para) > chunk_size:
                # paragraph itself is too long — hard-split it
                for i in range(0, len(para), chunk_size - overlap):
                    chunks.append(para[i:i + chunk_size])
                current = ""
            else:
                current = f"{tail}\n{para}".strip() if tail else para
    if current:
        chunks.append(current)
    return chunks


def chunk_document(pages, source_filename):
    """
    pages: list of {"page": int|None, "text": str}
    Returns list of chunk records:
        {"text": str, "source": filename, "page": int|None}
    """
    records = []
    for page in pages:
        for chunk_text in chunk_page_text(page["text"]):
            if chunk_text.strip():
                records.append({
                    "text": chunk_text.strip(),
                    "source": source_filename,
                    "page": page["page"],
                })
    return records
