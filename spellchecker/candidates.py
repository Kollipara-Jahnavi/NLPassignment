"""Candidate generation: edit distance, phonetic similarity and dictionary lookup."""
from __future__ import annotations

import string
from dataclasses import dataclass
from functools import lru_cache
from typing import List, Set, Tuple

from .lexicon import Lexicon

_ALPHABET = string.ascii_lowercase + "'"
# edits2 explodes combinatorially with word length; beyond this a word is far
# more likely to be a name/term than a typo, so we do not search distance 2.
_MIN_EDITS2_LEN = 4
_MAX_EDITS2_LEN = 14
_PHONETIC_MAX_DISTANCE = 3
_MAX_CANDIDATES = 15


@dataclass(frozen=True)
class RawCandidate:
    word: str
    distance: int
    operation: str


def damerau_levenshtein(a: str, b: str) -> int:
    """Optimal-string-alignment distance: insert, delete, substitute, transpose."""
    rows, cols = len(a) + 1, len(b) + 1
    d = [[0] * cols for _ in range(rows)]
    for i in range(rows):
        d[i][0] = i
    for j in range(cols):
        d[0][j] = j
    for i in range(1, rows):
        for j in range(1, cols):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + cost)
            if i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                d[i][j] = min(d[i][j], d[i - 2][j - 2] + 1)
    return d[-1][-1]


def edit_operation(typed: str, intended: str) -> str:
    """Name the error the writer made to turn ``intended`` into ``typed``.

    Only exact for distance 1; larger distances are reported as "multiple edits".
    """
    if damerau_levenshtein(typed, intended) != 1:
        return "multiple edits"
    if len(typed) < len(intended):
        return "deletion"  # a letter is missing from what was typed
    if len(typed) > len(intended):
        return "insertion"  # an extra letter was typed
    diffs = [i for i, (x, y) in enumerate(zip(typed, intended)) if x != y]
    if len(diffs) == 2 and typed[diffs[0]] == intended[diffs[1]] and typed[diffs[1]] == intended[diffs[0]]:
        return "transposition"
    return "substitution"


def edits1(word: str) -> Set[str]:
    """All strings one insertion/deletion/substitution/transposition away."""
    splits = [(word[:i], word[i:]) for i in range(len(word) + 1)]
    deletes = (l + r[1:] for l, r in splits if r)
    transposes = (l + r[1] + r[0] + r[2:] for l, r in splits if len(r) > 1)
    replaces = (l + c + r[1:] for l, r in splits if r for c in _ALPHABET)
    inserts = (l + c + r for l, r in splits for c in _ALPHABET)
    found = set(deletes) | set(transposes) | set(replaces) | set(inserts)
    found.discard(word)
    return found


def _drop_repeats(s: str) -> str:
    return "".join(ch for i, ch in enumerate(s) if i == 0 or ch != s[i - 1])


@lru_cache(maxsize=None)
def phonetic_key(word: str) -> str:
    """Compact Metaphone-style code: words that sound alike share a key.

    Simplified on purpose (single pass, English only) - good enough to pull in
    candidates such as ``fone -> phone`` that are too far for edit distance.
    """
    w = "".join(ch for ch in word.lower() if ch.isalpha() and ch.isascii())
    if not w:
        return ""
    for prefix, repl in (("kn", "n"), ("gn", "n"), ("pn", "n"), ("wr", "r"), ("ps", "s"), ("wh", "w")):
        if w.startswith(prefix):
            w = repl + w[2:]
            break
    if w[0] == "x":
        w = "s" + w[1:]
    out: List[str] = []
    i = 0
    while i < len(w):
        ch = w[i]
        nxt = w[i + 1] if i + 1 < len(w) else ""
        if ch in "aeiou":
            if i == 0:
                out.append("a")  # keep a single marker for a leading vowel
        elif ch == "c":
            if w[i:i + 3] == "cia" or nxt in ("e", "i", "y"):
                out.append("s")
            elif nxt == "h":
                out.append("x")
                i += 1
            else:
                out.append("k")
        elif ch == "g":
            if nxt == "h" and i + 2 < len(w) and w[i + 2] not in "aeiou":
                i += 1  # silent "gh" as in "night"
            elif nxt in ("e", "i", "y"):
                out.append("j")
            else:
                out.append("k")
        elif ch == "p":
            out.append("f" if nxt == "h" else "p")
            i += 1 if nxt == "h" else 0
        elif ch == "s" and nxt == "h":
            out.append("x")
            i += 1
        elif ch == "t" and nxt == "h":
            out.append("0")
            i += 1
        elif ch == "t" and w[i:i + 3] in ("tio", "tia"):
            out.append("x")
        elif ch == "d" and nxt == "g" and i + 2 < len(w) and w[i + 2] in "eiy":
            out.append("j")
            i += 1
        elif ch == "b" and i == len(w) - 1 and i > 0 and w[i - 1] == "m":
            pass  # silent final "b" as in "thumb"
        elif ch in "hwy":
            if nxt in tuple("aeiou") and (not out or out[-1] not in "ctsgp"):
                out.append(ch)
        elif ch == "q":
            out.append("k")
        elif ch == "v":
            out.append("f")
        elif ch == "z":
            out.append("s")
        elif ch == "x":
            out.append("ks")
        else:
            out.append(ch)
        i += 1
    return _drop_repeats("".join(out))


class CandidateGenerator:
    """Combine three candidate sources and annotate each with its edit distance."""

    def __init__(self, lexicon: Lexicon) -> None:
        self._lex = lexicon
        self.generate = lru_cache(maxsize=50000)(self._generate)

    def _generate(self, word: str) -> Tuple[RawCandidate, ...]:
        if not word or not word.isascii():
            return ()  # the lexicon is English; nothing sensible to propose
        pool = self._lex.pool
        found = {c for c in edits1(word) if c in pool}
        if not found and _MIN_EDITS2_LEN <= len(word) <= _MAX_EDITS2_LEN:
            found = {e2 for e1 in edits1(word) for e2 in edits1(e1) if e2 in pool}
        for candidate in self._lex.phonetic_index.get(phonetic_key(word), ()):
            if candidate != word and damerau_levenshtein(word, candidate) <= _PHONETIC_MAX_DISTANCE:
                found.add(candidate)
        found.discard(word)
        ranked = sorted(
            ((damerau_levenshtein(word, c), c) for c in found),
            key=lambda dc: (dc[0], -self._lex.freq(dc[1])),
        )
        return tuple(RawCandidate(c, d, edit_operation(word, c)) for d, c in ranked[:_MAX_CANDIDATES])

