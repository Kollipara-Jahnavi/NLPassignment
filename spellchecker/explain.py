"""Human-readable reasons shown next to every suggestion."""
from __future__ import annotations

import math
from typing import Optional

from .results import CandidateInfo

_OPERATION_TEXT = {
    "transposition": "two adjacent letters are swapped",
    "substitution": "one letter is different",
    "insertion": "there is one extra letter",
    "deletion": "one letter is missing",
}


def _edit_phrase(c: CandidateInfo) -> str:
    if c.distance == 1 and c.operation in _OPERATION_TEXT:
        return f"1 edit away ({_OPERATION_TEXT[c.operation]})"
    return f"{c.distance} edits away"


def _context_phrase(prev: Optional[str], nxt: Optional[str]) -> str:
    left = prev if prev not in (None, "<s>") else "…"
    right = nxt if nxt not in (None, "</s>") else "…"
    return f"“{left} ___ {right}”"


def non_word_corrected(original: str, best: CandidateInfo, prev, nxt) -> str:
    sound = "sounds alike" if best.phonetic_similarity >= 0.99 else "sounds similar"
    return (
        f"“{original}” is not in the dictionary. “{best.word}” is {_edit_phrase(best)}, {sound}, "
        f"and fits the context {_context_phrase(prev, nxt)} "
        f"(context probability {best.context_prob:.0%}, overall score {best.score:.2f})."
    )


def non_word_uncertain(original: str, best: Optional[CandidateInfo], threshold: float, reason: str) -> str:
    if best is None:
        return f"“{original}” is not in the dictionary and no close word was found; {reason} Original kept."
    return (
        f"“{original}” is not in the dictionary, but no candidate is convincing: best is “{best.word}” "
        f"(score {best.score:.2f}; needs {threshold:.2f}). {reason} Original kept — please confirm."
    )


def real_word_corrected(original: str, alt: str, gain: float, prev, nxt) -> str:
    return (
        f"“{original}” is a valid word, but in {_context_phrase(prev, nxt)} “{alt}” is about "
        f"{math.exp(min(gain, 20)):.0f}× more likely. Likely confusion between “{original}” and “{alt}”."
    )


def real_word_uncertain(original: str, alt: str, gain: float, prev, nxt) -> str:
    return (
        f"“{original}” is valid, but “{alt}” fits {_context_phrase(prev, nxt)} somewhat better "
        f"(~{math.exp(min(gain, 20)):.0f}× more likely). Evidence is not strong enough to change it — please confirm."
    )
