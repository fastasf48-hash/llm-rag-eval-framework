from __future__ import annotations

from importlib import resources

from pydantic import BaseModel


class Chunk(BaseModel):
    doc_id: str
    chunk_id: str
    title: str
    text: str


def load_knowledge_base(extra_docs: dict[str, str] | None = None) -> list[Chunk]:
    """Load the markdown knowledge base. Each document becomes one chunk per line.

    ``extra_docs`` ({doc_id: markdown}) lets tests add documents, e.g. a poisoned one.
    """
    docs: dict[str, str] = {}
    for path in sorted(resources.files("aijudge.app").joinpath("kb").iterdir(), key=lambda p: p.name):
        if path.name.endswith(".md"):
            docs[path.name.removesuffix(".md")] = path.read_text(encoding="utf-8")
    docs.update(extra_docs or {})

    chunks: list[Chunk] = []
    for doc_id, markdown in docs.items():
        lines = [line.strip() for line in markdown.splitlines() if line.strip()]
        title = lines[0].lstrip("# ").strip() if lines and lines[0].startswith("#") else doc_id
        body = [line for line in lines if not line.startswith("#")]
        for i, line in enumerate(body):
            chunks.append(Chunk(doc_id=doc_id, chunk_id=f"{doc_id}#{i}", title=title, text=line))
    return chunks
