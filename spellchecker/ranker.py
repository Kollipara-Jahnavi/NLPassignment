"""Candidate ranking: lexical similarity + phonetic similarity + frequency + context."""
from __future__ import annotations

import math
from typing import List, Optional, Sequence

from .candidates import RawCandidate, damerau_levenshtein, phonetic_key
from .config import Params
from .context import BigramLM
from .lexicon import Lexicon
from .results import CandidateInfo


class Ranker:
    """Score = w_edit*edit + w_phon*phonetic + w_freq*frequency + w_ctx*context.

    Why these four signals (see report): edit distance models typing slips,
    phonetic similarity models "write it as it sounds" errors that are many edits
    apart, the frequency prior prefers common words, and the bigram context is the
    only signal that separates candidates that look equally plausible in isolation.
    """

    def __init__(self, lexicon: Lexicon, lm: BigramLM) -> None:
        self._lex = lexicon
        self._lm = lm
        self._log_max_freq = math.log1p(lexicon.max_freq)

    def rank(
        self,
        typed: str,
        raw: Sequence[RawCandidate],
        prev: Optional[str],
        nxt: Optional[str],
        params: Params,
    ) -> List[CandidateInfo]:
        context_probs = self._context_probs(raw, prev, nxt, params)
        typed_key = phonetic_key(typed)
        ranked: List[CandidateInfo] = []
        for cand, ctx_prob in zip(raw, context_probs):
            edit_sim = 1.0 - cand.distance / max(len(typed), len(cand.word))
            phon_sim = self._phonetic_similarity(typed_key, phonetic_key(cand.word))
            freq = self._lex.freq(cand.word)
            freq_norm = math.log1p(freq) / self._log_max_freq
            score = (
                params.w_edit * edit_sim
                + params.w_phon * phon_sim
                + params.w_freq * freq_norm
                + params.w_ctx * ctx_prob
            )
            ranked.append(CandidateInfo(cand.word, score, cand.distance, cand.operation, phon_sim, freq, ctx_prob))
        ranked.sort(key=lambda c: (-c.score, -c.frequency))
        return ranked

    @staticmethod
    def _phonetic_similarity(key_a: str, key_b: str) -> float:
        if not key_a or not key_b:
            return 0.0
        if key_a == key_b:
            return 1.0
        return max(0.0, 1.0 - damerau_levenshtein(key_a, key_b) / max(len(key_a), len(key_b)))

    def _context_probs(
        self, raw: Sequence[RawCandidate], prev: Optional[str], nxt: Optional[str], params: Params
    ) -> List[float]:
        """Softmax of bigram context scores across the candidates.

        Context can only help when it discriminates, so with a single candidate or
        no neighbours at all every candidate gets a neutral 0.5.
        """
        if len(raw) == 1 or (prev is None and nxt is None):
            return [0.5] * len(raw)
        scores = [self._lm.context_log_score(prev, c.word, nxt) / params.ctx_temperature for c in raw]
        top = max(scores)
        exps = [math.exp(s - top) for s in scores]
        total = sum(exps)
        return [e / total for e in exps]
