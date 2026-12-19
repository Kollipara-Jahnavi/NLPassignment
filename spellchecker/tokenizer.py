"""Tokenisation and small text helpers.

Two tokenisers exist on purpose. ``unicode_aware=False`` is the generic
``\\w+`` tokeniser used by the Task A application. It is fine for English but
splits Devanagari words at vowel signs (they are combining marks, which ``\\w``
does not match); Task B documents this failure and ``unicode_aware=True`` is the
fix.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List

_GENERIC = re.compile(r"\w+(?:['’]\w+)*")
# Devanagari block minus the danda/double danda (U+0964/0965), which are punctuation.
_UNICODE_AWARE = re.compile(r"[\u0900-\u0963\u0966-\u097F]+|\w+(?:['’]\w+)*")
_DEVANAGARI = re.compile(r"[\u0900-\u097F]")
# Danda characters end sentences in Hindi text.
_SENTENCE_END = re.compile(r"[.!?\n\u0964\u0965]")


@dataclass(frozen=True)
class Token:
    text: str
    start: int
    end: int
    sentence: int  # index of the sentence this word belongs to
    first_in_sentence: bool


def tokenize(text: str, unicode_aware: bool = False) -> List[Token]:
    """Split ``text`` into word tokens with character offsets and sentence ids."""
    pattern = _UNICODE_AWARE if unicode_aware else _GENERIC
    tokens: List[Token] = []
    sentence = 0
    previous_end = 0
    for match in pattern.finditer(text):
        gap = text[previous_end:match.start()]
        starts_sentence = not tokens or bool(_SENTENCE_END.search(gap))
        if tokens and starts_sentence:
            sentence += 1
        tokens.append(Token(match.group(), match.start(), match.end(), sentence, starts_sentence))
        previous_end = match.end()
    return tokens


def has_devanagari(text: str) -> bool:
    return bool(_DEVANAGARI.search(text))


def normalise(word: str) -> str:
    """Lower-case and map the typographic apostrophe to ASCII for lexicon lookup."""
    return word.replace("’", "'").lower()


def match_case(original: str, replacement: str) -> str:
    """Give ``replacement`` the capitalisation pattern of ``original``."""
    if len(original) > 1 and original.isupper():
        return replacement.upper()
    if original[:1].isupper():
        return replacement[:1].upper() + replacement[1:]
    return replacement
