"""
Document loaders.

Each loader returns a list of "pages": dicts of the shape
    {"page": <int, 1-indexed, or None for formats without pages>, "text": <str>}

Keeping page-level granularity is what lets the pipeline cite an exact
report name + page number for every answer.
"""
import os
import fitz  # PyMuPDF
import docx


def load_pdf(path):
    pages = []
    doc = fitz.open(path)
    try:
        for i, page in enumerate(doc):
            text = page.get_text("text").strip()
            if text:
                pages.append({"page": i + 1, "text": text})
    finally:
        doc.close()
    return pages


def load_docx(path):
    """
    DOCX has no native 'page' concept (pagination is a rendering detail).
    We approximate sections by splitting on page breaks where present,
    and fall back to a single logical block otherwise.
    """
    d = docx.Document(path)
    pages = []
    current = []
    page_num = 1
    for para in d.paragraphs:
        current.append(para.text)
        # crude page-break heuristic: a run with a page break renders as a new page
        for run in para.runs:
            if run._element.findall(
                ".//{http://schemas.openxmlformats.org/wordprocessingml/2006/main}br"
            ):
                for br in run._element.findall(
                    ".//{http://schemas.openxmlformats.org/wordprocessingml/2006/main}br"
                ):
                    if br.get(
                        "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}type"
                    ) == "page":
                        text = "\n".join(current).strip()
                        if text:
                            pages.append({"page": page_num, "text": text})
                        current = []
                        page_num += 1
    text = "\n".join(current).strip()
    if text:
        pages.append({"page": page_num, "text": text})
    if not pages:
        # No text extracted paragraph-by-paragraph (rare) — fall back to whole doc
        full_text = "\n".join(p.text for p in d.paragraphs).strip()
        if full_text:
            pages.append({"page": 1, "text": full_text})
    return pages


def load_txt(path):
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        text = f.read().strip()
    return [{"page": None, "text": text}] if text else []


LOADERS = {
    ".pdf": load_pdf,
    ".docx": load_docx,
    ".txt": load_txt,
}


def load_document(path):
    """Dispatch to the correct loader based on file extension. Returns [] for unsupported types."""
    ext = os.path.splitext(path)[1].lower()
    loader = LOADERS.get(ext)
    if loader is None:
        return []
    return loader(path)


def is_supported(filename):
    return os.path.splitext(filename)[1].lower() in LOADERS
