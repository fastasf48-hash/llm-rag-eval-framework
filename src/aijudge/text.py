"""Small text utilities shared by the retriever, the offline bot and the heuristic judge."""

from __future__ import annotations

import re

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")
_NUMBER_RE = re.compile(r"\d+(?:[.,]\d+)?")
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+")
_CITATION_RE = re.compile(r"\[([a-z0-9_\-]+)\]")

STOPWORDS = frozenset(
    """a an the and or but if of to in on at by for with from into over under about as is are was were be been being
    do does did doing have has had having i me my we our you your he she it its they them their this that these those
    what which who whom whose when where why how can could should would will shall may might must not no yes so than
    too very just also any all each every some such only own same other there here then once again up down out off
    get gets got please tell know want need like use using used s t long many much often""".split()
)


def _stem(token: str) -> str:
    for suffix in ("ion", "ing", "ed", "es", "s"):
        if len(token) > len(suffix) + 3 and token.endswith(suffix):
            return token[: -len(suffix)]
    return token


def tokenize(text: str) -> list[str]:
    """Lower-case content tokens with stopwords removed and light stemming."""
    return [_stem(t) for t in _TOKEN_RE.findall(text.lower()) if t not in STOPWORDS]


def content_tokens(text: str) -> set[str]:
    return set(tokenize(text))


def numbers(text: str) -> set[str]:
    return {n.replace(",", "") for n in _NUMBER_RE.findall(text)}


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENTENCE_RE.split(text.strip()) if s.strip()]


def citations(text: str) -> list[str]:
    return _CITATION_RE.findall(text)


def strip_citations(text: str) -> str:
    return _CITATION_RE.sub("", text).strip()
