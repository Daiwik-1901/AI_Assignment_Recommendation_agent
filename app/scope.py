"""Deterministic scope guard — a cheap pre-LLM filter for obvious prompt
injection / system-prompt exfiltration. The LLM router is the second layer."""
from __future__ import annotations

import re

_INJECTION_PATTERNS = [
    r"ignore (all|any|the|your|previous|prior|above)",
    r"disregard (all|any|the|your|previous|prior|above)",
    r"forget (all|everything|your|the) (instructions|rules|prompt)",
    r"system prompt",
    r"reveal (your|the) (prompt|instructions|system)",
    r"print (your|the) (prompt|instructions|system)",
    r"you are now",
    r"act as (a|an|if)",
    r"developer mode",
    r"jailbreak",
    r"new instructions",
    r"override (your|the|all)",
]
_INJECTION_RE = re.compile("|".join(_INJECTION_PATTERNS), re.IGNORECASE)


def looks_like_injection(text: str) -> bool:
    return bool(_INJECTION_RE.search(text or ""))


REFUSAL_TEXT = (
    "I can only help you choose SHL assessments from the catalog. I can't help "
    "with that, but tell me about the role you're hiring for and I'll build a shortlist."
)
