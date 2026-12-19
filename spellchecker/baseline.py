"""Conventional dictionary + edit-distance spell checker used as the baseline.

It is intentionally the textbook (Norvig-style) design: any word missing from the
dictionary is replaced by the most frequent dictionary word within edit distance 1
(else 2). It has no context model, no protection for names/acronyms/terms and no
abstention, and it uses the plain dictionary (without the domain lexicon).
"""
from __future__ import annotations

from typing import Optional

from .candidates import edits1
from .lexicon import Lexicon
from .results import CORRECTED, NON_WORD, UNCERTAIN, CheckResult, TokenResult
from .tokenizer import match_case, normalise, tokenize

_MAX_EDITS2_LEN = 14


class DictionaryBaseline:
    def __init__(self, lexicon: Lexicon, unicode_aware: bool = False) -> None:
        self._lex = lexicon
        self.unicode_aware = unicode_aware

    def check(self, text: str) -> CheckResult:
        results = []
        for tok in tokenize(text, self.unicode_aware):
            low = normalise(tok.text)
            result = TokenResult(tok.start, tok.end, tok.text)
            if any(ch.isdigit() or ch == "_" for ch in tok.text) or low in self._lex.base_known:
                results.append(result)
                continue
            result.kind = NON_WORD
            best = self._most_frequent_neighbour(low)
            if best is None:
                result.status = UNCERTAIN
                result.explanation = "Not in dictionary; no candidate found."
            else:
                result.status = CORRECTED
                result.suggestion = match_case(tok.text, best)
                result.explanation = f"Most frequent dictionary word within edit distance of “{tok.text}”."
            results.append(result)
        return CheckResult(text, results)

    def _most_frequent_neighbour(self, word: str) -> Optional[str]:
        if not word.isascii():
            return None
        pool = self._lex.pool - self._lex.domain
        candidates = {c for c in edits1(word) if c in pool}
        if not candidates and 4 <= len(word) <= _MAX_EDITS2_LEN:
            candidates = {e2 for e1 in edits1(word) for e2 in edits1(e1) if e2 in pool}
        if not candidates:
            return None
        return max(candidates, key=self._lex.freq)
