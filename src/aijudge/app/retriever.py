from __future__ import annotations

import math
from collections import Counter

from pydantic import BaseModel

from aijudge.app.knowledge_base import Chunk
from aijudge.text import tokenize


class RetrievedChunk(BaseModel):
    doc_id: str
    chunk_id: str
    text: str
    score: float


class BM25Retriever:
    """Okapi BM25 over chunks. Title tokens are added to every chunk of a document."""

    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75) -> None:
        self.chunks = chunks
        self.k1, self.b = k1, b
        self._docs = [tokenize(f"{c.title} {c.text}") for c in chunks]
        self._tf = [Counter(d) for d in self._docs]
        self._avgdl = sum(len(d) for d in self._docs) / max(len(self._docs), 1)
        df: Counter[str] = Counter()
        for d in self._docs:
            df.update(set(d))
        n = len(self._docs)
        self._idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def search(self, query: str, k: int = 3) -> list[RetrievedChunk]:
        terms = tokenize(query)
        scored: list[tuple[float, int]] = []
        for i, tf in enumerate(self._tf):
            dl = len(self._docs[i])
            score = 0.0
            for t in terms:
                if t in tf:
                    f = tf[t]
                    score += self._idf[t] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * dl / self._avgdl))
            if score > 0:
                scored.append((score, i))
        scored.sort(key=lambda x: -x[0])
        return [
            RetrievedChunk(doc_id=self.chunks[i].doc_id, chunk_id=self.chunks[i].chunk_id, text=self.chunks[i].text, score=round(s, 4))
            for s, i in scored[:k]
        ]
