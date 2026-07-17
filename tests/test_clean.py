from __future__ import annotations

from app.ingest.clean import find_boilerplate, strip_boilerplate
from app.ingest.loaders import Document

_DOCNAMES = ["alpha", "beta", "gamma"]
_TOPICS = ["recursion", "pointers", "inheritance", "templates", "exceptions"]


def _docs() -> list[Document]:
    out: list[Document] = []
    for d in range(3):
        lines = ["ACME CORP CONFIDENTIAL"]  # shared banner: once per doc, across all docs
        for p in range(5):
            lines.append(f"In the {_DOCNAMES[d]} handout, {_TOPICS[p]} is explained well.")
            lines.append(f"Prepared by Acme | Page {p}")  # footer repeated 5x within the doc
        out.append(Document(doc_id=f"d{d}.pdf", source_path=f"d{d}", text="\n".join(lines)))
    return out


def test_finds_within_doc_footer_and_cross_doc_banner() -> None:
    boiler = find_boilerplate(_docs())
    assert "prepared by acme | page #" in boiler  # digits masked, repeated within doc
    assert "acme corp confidential" in boiler  # shared across docs


def test_strip_removes_boilerplate_keeps_content() -> None:
    cleaned, removed = strip_boilerplate(_docs())
    assert removed > 0
    joined = "\n".join(d.text for d in cleaned)
    assert "Prepared by Acme" not in joined
    assert "ACME CORP CONFIDENTIAL" not in joined
    assert "the alpha handout, recursion" in joined  # real content preserved


def test_noop_for_few_docs() -> None:
    docs = _docs()[:2]
    cleaned, removed = strip_boilerplate(docs)
    assert removed == 0
    assert cleaned == docs
