"""Load PDFs and markdown/text from data/raw into Documents."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

SUPPORTED = {".pdf", ".md", ".markdown", ".txt"}


@dataclass
class Document:
    doc_id: str  # path relative to raw dir, forward-slashed
    source_path: str
    text: str


def load_pdf(path: Path) -> str:
    import fitz  # PyMuPDF

    parts: list[str] = []
    with fitz.open(path) as doc:
        for page in doc:
            parts.append(page.get_text("text"))
    return "\n".join(parts)


def load_text(path: Path) -> str:
    return path.read_text(encoding="utf-8", errors="ignore")


def load_documents(raw_dir: str) -> list[Document]:
    root = Path(raw_dir)
    if not root.exists():
        raise FileNotFoundError(f"Raw data dir not found: {root.resolve()}")

    docs: list[Document] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in SUPPORTED:
            continue
        text = load_pdf(path) if path.suffix.lower() == ".pdf" else load_text(path)
        text = text.strip()
        if not text:
            continue
        doc_id = str(path.relative_to(root)).replace("\\", "/")
        docs.append(Document(doc_id=doc_id, source_path=str(path), text=text))
    return docs
