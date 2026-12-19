"""Task B enhancement: word-level language identification for Hindi-English text.

The goal is not to spell-check Hindi but to stop the English checker from
touching words that are not English: Devanagari text, Romanized Hindi
("Hinglish") and words that are valid in both languages ("to", "main", "the").
"""
from __future__ import annotations

import math
from collections import Counter
from typing import Dict, Iterable, List, Sequence

from .lexicon import Lexicon
from .tokenizer import Token, has_devanagari, normalise

EN = "en"
HI_LATN = "hi-latn"  # Romanized Hindi
HI_DEVA = "hi-deva"  # Devanagari script
UNKNOWN = "unk"  # cannot tell; the checker must not auto-correct
_AMBIGUOUS = "ambiguous"

# A Romanized-Hindi word whose relative frequency in the English corpus is at least
# this (about 50 per million words) is also a common English word (to, is, me, do,
# the...), so its language must come from context. Relative, so it does not depend
# on which corpus supplied the counts.
_ENGLISH_COMMON_RELFREQ = 4.3e-5
_CONTEXT_WINDOW = 2


class _CharBigramModel:
    """Naive-Bayes character-bigram model of one language's spelling.

    Bigrams rather than trigrams: with only a few hundred Hinglish training words,
    trigram counts are too sparse (57% recall vs 72% for bigrams at a 4% English
    false-positive rate in a hold-out check against /usr/share/dict/words).
    """

    def __init__(self, words: Iterable[str]) -> None:
        self._counts: Counter = Counter()
        for word in words:
            self._counts.update(self._bigrams(word))
        self._total = sum(self._counts.values())
        self._space = 27 ** 2  # add-0.5 smoothing over the possible bigram space

    @staticmethod
    def _bigrams(word: str) -> List[str]:
        padded = f"^{word}$"
        return [padded[i:i + 2] for i in range(len(padded) - 1)]

    def avg_log_prob(self, word: str) -> float:
        grams = self._bigrams(word)
        total = sum(math.log((self._counts[g] + 0.5) / (self._total + 0.5 * self._space)) for g in grams)
        return total / len(grams)


class WordLanguageIdentifier:
    """Label every token as English, Romanized Hindi, Devanagari or unknown."""

    def __init__(self, lexicon: Lexicon, hinglish_words: Iterable[str], margin: float) -> None:
        self._lex = lexicon
        self._hinglish = {w for w in hinglish_words}
        self._margin = margin
        english_words = [w for w in lexicon.pool if w.isalpha()]
        self._en_model = _CharBigramModel(english_words)
        self._hi_model = _CharBigramModel(self._hinglish)

    def identify(self, tokens: Sequence[Token]) -> List[str]:
        labels = [self._first_pass(t.text) for t in tokens]
        for i, label in enumerate(labels):
            if label == _AMBIGUOUS:
                labels[i] = self._resolve(i, labels, tokens)
        return labels

    def _first_pass(self, text: str) -> str:
        if has_devanagari(text):
            return HI_DEVA
        word = normalise(text)
        if not word.isascii() or not word.replace("'", "").isalpha():
            return UNKNOWN
        in_hindi = word in self._hinglish
        english_relfreq = self._lex.freq(word) / self._lex.total
        if in_hindi:
            return _AMBIGUOUS if english_relfreq >= _ENGLISH_COMMON_RELFREQ else HI_LATN
        if word in self._lex.known:
            return EN
        # Out of both lexicons: fall back on how the word is spelled.
        diff = self._hi_model.avg_log_prob(word) - self._en_model.avg_log_prob(word)
        if diff >= self._margin:
            return HI_LATN
        if diff <= -self._margin:
            return EN
        return UNKNOWN

    @staticmethod
    def _resolve(index: int, labels: Sequence[str], tokens: Sequence[Token]) -> str:
        """Pick the language of an ambiguous word from nearby unambiguous words."""
        votes: Dict[str, float] = {EN: 0.0, HI_LATN: 0.0}
        sentence = tokens[index].sentence
        for j, label in enumerate(labels):
            if j == index or tokens[j].sentence != sentence or label not in (EN, HI_LATN, HI_DEVA):
                continue
            weight = 1.0 / abs(j - index) if abs(j - index) <= _CONTEXT_WINDOW else 0.1
            votes[HI_LATN if label != EN else EN] += weight
        if votes[HI_LATN] > votes[EN]:
            return HI_LATN
        return EN  # ties fall back to English, the language the checker is built for
