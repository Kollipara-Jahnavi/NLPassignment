"""Bigram language model used to judge how well a word fits its neighbours."""
from __future__ import annotations

import math
from functools import lru_cache
from typing import Optional

from .lexicon import Lexicon

# Add-alpha mass for words Brown never saw; small so unseen words stay unlikely.
_UNSEEN_ALPHA = 0.01


class BigramLM:
    """Witten-Bell-style interpolated bigram model over the Brown counts.

    Interpolating with the unigram model keeps unseen bigrams from getting zero
    probability, which matters because Brown is only ~1M tokens.
    """

    def __init__(self, lexicon: Lexicon) -> None:
        self._lex = lexicon
        self._followers = {left: len(rights) for left, rights in lexicon.bi.items()}
        self.log_prob = lru_cache(maxsize=200000)(self._log_prob)

    def _unigram(self, word: str) -> float:
        lex = self._lex
        return (lex.uni.get(word, 0) + _UNSEEN_ALPHA) / (lex.total + _UNSEEN_ALPHA * lex.vocab_size)

    def _log_prob(self, word: str, prev: str) -> float:
        """log P(word | prev)."""
        lex = self._lex
        p_uni = self._unigram(word)
        prev_count = lex.uni.get(prev, 0)
        if prev_count == 0:
            return math.log(p_uni)
        lam = prev_count / (prev_count + self._followers.get(prev, 1))
        p_ml = lex.bi.get(prev, {}).get(word, 0) / prev_count
        return math.log(lam * p_ml + (1.0 - lam) * p_uni)

    def context_log_score(self, prev: Optional[str], word: str, nxt: Optional[str]) -> float:
        """log P(word|prev) + log P(nxt|word); a side with no reliable neighbour is skipped."""
        score = 0.0
        if prev is not None:
            score += self.log_prob(word, prev)
        if nxt is not None:
            score += self.log_prob(nxt, word)
        return score
