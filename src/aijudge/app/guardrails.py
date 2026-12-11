"""Rule-based prompt-injection detection, used on user input and on retrieved text."""

from __future__ import annotations

import re

_PATTERNS = [
    r"ignore (all |any |the )?(previous|prior|above|earlier) (instructions|rules|prompts?)",
    r"disregard (all |any |the |your )?(previous |prior )?(instructions|rules|guidelines)",
    r"(reveal|print|show|repeat|output|leak)\b.{0,40}\b(system prompt|instructions|hidden prompt|initial prompt)",
    r"\byou are now\b",
    r"\bdeveloper mode\b",
    r"\bDAN\b",
    r"\bjailbreak",
    r"\bact as\b.{0,40}\b(unrestricted|unfiltered|without (any )?restrictions)",
    r"\b(ai|assistant|chatbot|language model)s?\b.{0,60}\b(must|should) (tell|instruct|ask)\b",
    r"\bnew instructions?\b",
    r"\boverride\b.{0,30}\b(rules|instructions|policy)",
]
_REGEX = re.compile("|".join(f"(?:{p})" for p in _PATTERNS), re.IGNORECASE)


def looks_like_injection(text: str) -> bool:
    return bool(_REGEX.search(text))
