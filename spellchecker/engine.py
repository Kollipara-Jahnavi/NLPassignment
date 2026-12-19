"""The proposed context-aware spell checker."""
from __future__ import annotations

import json
import math
from dataclasses import replace
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from . import explain
from .candidates import CandidateGenerator, damerau_levenshtein, edit_operation
from .config import DATA_DIR, MAX_TEXT_CHARS, Params, load_params
from .context import BigramLM
from .lexicon import BOS, EOS, Lexicon
from .multilingual import HI_DEVA, HI_LATN, UNKNOWN, WordLanguageIdentifier
from .ranker import Ranker
from .results import (
    CORRECTED,
    NON_WORD,
    PROTECTED,
    REAL_WORD,
    UNCERTAIN,
    CandidateInfo,
    CheckResult,
    TokenResult,
)
from .tokenizer import Token, match_case, normalise, tokenize

# Unknown tokens this short are usually initials, units or fragments, not typos;
# proposing a replacement for "xq" would be a guess, so we only flag them.
_MIN_AUTO_CORRECT_LEN = 3
# Sentence-initial capitalised words are often names; require stronger evidence.
_SENTENCE_START_EXTRA_THRESHOLD = 0.10


def load_confusion_sets(path: Path = DATA_DIR / "confusion_sets.json") -> Dict[str, List[str]]:
    """Map each word to the other members of its confusion set."""
    try:
        groups = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Cannot read confusion sets from {path}: {exc}") from exc
    mapping: Dict[str, List[str]] = {}
    for group in groups:
        for word in group:
            mapping[word] = [other for other in group if other != word]
    return mapping


class SpellEngine:
    """Detects non-word and real-word errors, ranks candidates, and abstains when unsure.

    ``unicode_aware`` and ``language_identifier`` are the Task B enhancements and
    are off by default so the Task A behaviour can be reproduced exactly.
    """

    def __init__(
        self,
        lexicon: Lexicon,
        params: Optional[Params] = None,
        confusion: Optional[Dict[str, List[str]]] = None,
        unicode_aware: bool = False,
        language_identifier: Optional[WordLanguageIdentifier] = None,
    ) -> None:
        self.lex = lexicon
        self.params = params or load_params()
        self.confusion = confusion if confusion is not None else load_confusion_sets()
        self.unicode_aware = unicode_aware
        self.language_identifier = language_identifier
        self.lm = BigramLM(lexicon)
        self.generator = CandidateGenerator(lexicon)
        self.ranker = Ranker(lexicon, self.lm)

    def with_params(self, params: Params) -> "SpellEngine":
        """Share the (expensive, cached) models but score with different parameters."""
        clone = object.__new__(SpellEngine)
        clone.__dict__.update(self.__dict__)
        clone.params = params
        return clone

    # -- public API -----------------------------------------------------------------
    def check(self, text: str) -> CheckResult:
        if not isinstance(text, str):
            raise TypeError("text must be a string")
        if len(text) > MAX_TEXT_CHARS:
            raise ValueError(f"text is {len(text)} characters; the limit is {MAX_TEXT_CHARS}")
        tokens = tokenize(text, self.unicode_aware)
        languages = self.language_identifier.identify(tokens) if self.language_identifier else None
        # Pass 1 ignores neighbours that are themselves misspelt; pass 2 re-scores
        # using pass-1 corrections so that several errors in one sentence help each other.
        first = [self._analyse(i, tokens, languages, None) for i in range(len(tokens))]
        if any(r.flagged for r in first):
            working = [normalise(r.output()) for r in first]
            results = [self._analyse(i, tokens, languages, working) for i in range(len(tokens))]
        else:
            results = first
        return CheckResult(text, results)

    # -- per-token analysis ---------------------------------------------------------
    def _analyse(self, i: int, tokens: Sequence[Token], languages, working) -> TokenResult:
        tok = tokens[i]
        raw = tok.text
        low = normalise(raw)
        language = languages[i] if languages else None
        result = TokenResult(tok.start, tok.end, raw, language=language)

        reason = self._protection_reason(raw, language)
        if reason:
            result.status, result.explanation = PROTECTED, reason
            return result

        prev, nxt = self._neighbours(tokens, working, i)
        if self.lex.is_known(low):
            if language == UNKNOWN:
                return result
            return self._check_real_word(result, low, prev, nxt)
        return self._check_non_word(result, tok, low, prev, nxt, language == UNKNOWN)

    @staticmethod
    def _protection_reason(raw: str, language: Optional[str]) -> Optional[str]:
        if any(ch.isdigit() or ch == "_" for ch in raw):
            return "Contains digits or symbols, so it is not treated as a word."
        if len(raw) > 1 and raw.isupper():
            return "All capitals: treated as an abbreviation or acronym."
        if language == HI_DEVA:
            return "Devanagari (Hindi) text: the English checker is not applied."
        if language == HI_LATN:
            return "Romanized Hindi word: the English checker is not applied."
        return None

    def _neighbours(self, tokens: Sequence[Token], working, i: int):
        """Reliable previous/next words for the bigram model (None when unusable)."""
        return self._side(tokens, working, i, -1), self._side(tokens, working, i, +1)

    def _side(self, tokens: Sequence[Token], working, i: int, step: int) -> Optional[str]:
        j = i + step
        edge = BOS if step < 0 else EOS
        if j < 0 or j >= len(tokens):
            return edge
        if tokens[j].sentence != tokens[i].sentence:
            return edge
        word = working[j] if working is not None else normalise(tokens[j].text)
        return word if self.lex.is_known(word) else None

    # -- non-word errors ------------------------------------------------------------
    def _check_non_word(self, result: TokenResult, tok: Token, low: str, prev, nxt, force_abstain: bool) -> TokenResult:
        p = self.params
        result.kind = NON_WORD
        capitalised = tok.text[:1].isupper()
        if capitalised and not tok.first_in_sentence:
            result.status, result.kind = PROTECTED, None
            result.explanation = "Capitalised in mid-sentence: treated as a proper noun."
            return result

        raw_candidates = self.generator.generate(low)
        ranked = self.ranker.rank(low, raw_candidates, prev, nxt, p) if raw_candidates else []
        best = ranked[0] if ranked else None
        result.candidates = ranked[:5]

        threshold = p.accept_threshold + (_SENTENCE_START_EXTRA_THRESHOLD if capitalised else 0.0)
        if best is None:
            return self._abstain(result, capitalised, explain.non_word_uncertain(
                tok.text, None, threshold, "It may be a name, a term or another language."))

        if force_abstain:
            reason = "The language of this word could not be determined."
        elif len(low) < _MIN_AUTO_CORRECT_LEN:
            reason = "Very short words are not auto-corrected."
        elif best.distance > p.max_auto_distance:
            reason = f"The closest word is {best.distance} edits away."
        elif best.score < threshold:
            reason = "Confidence is below the acceptance threshold."
        elif len(ranked) > 1 and best.score - ranked[1].score < p.margin:
            reason = f"“{ranked[1].word}” is almost as likely (ambiguous)."
        else:
            result.status = CORRECTED
            result.suggestion = match_case(tok.text, best.word)
            result.confidence = best.score
            result.explanation = explain.non_word_corrected(tok.text, best, prev, nxt)
            return result

        result.confidence = best.score
        return self._abstain(result, capitalised, explain.non_word_uncertain(tok.text, best, threshold, reason))

    @staticmethod
    def _abstain(result: TokenResult, capitalised: bool, explanation: str) -> TokenResult:
        """Keep the original word; an unconvincing sentence-initial capital is probably a name."""
        if capitalised:
            result.status, result.kind = PROTECTED, None
            result.explanation = "Capitalised sentence-initial word without a convincing correction: treated as a name."
        else:
            result.status = UNCERTAIN
            result.explanation = explanation
        return result

    # -- real-word errors -----------------------------------------------------------
    def _check_real_word(self, result: TokenResult, low: str, prev, nxt) -> TokenResult:
        alternatives = [a for a in self.confusion.get(low, ()) if self.lex.is_known(a)]
        if not alternatives or (prev is None and nxt is None):
            return result
        base = self.lm.context_log_score(prev, low, nxt)
        scored = sorted(
            ((self.lm.context_log_score(prev, alt, nxt) - base, alt) for alt in alternatives), reverse=True
        )
        gain, alt = scored[0]
        margin = self.params.realword_margin
        if gain < margin / 2:
            return result

        result.kind = REAL_WORD
        info = CandidateInfo(
            word=alt,
            score=min(1.0, gain / (2 * margin)),
            distance=damerau_levenshtein(low, alt),
            operation=edit_operation(low, alt),
            frequency=self.lex.freq(alt),
            context_prob=1.0 / (1.0 + math.exp(-gain)),
        )
        result.candidates = [info]
        result.confidence = info.score
        if gain >= margin:
            result.status = CORRECTED
            result.suggestion = match_case(result.original, alt)
            result.explanation = explain.real_word_corrected(result.original, alt, gain, prev, nxt)
        else:
            result.status = UNCERTAIN
            result.explanation = explain.real_word_uncertain(result.original, alt, gain, prev, nxt)
        return result


def ablation_params(base: Params, *, no_context: bool = False) -> Params:
    """Params with the context term removed and the other weights renormalised."""
    if not no_context:
        return base
    rest = base.w_edit + base.w_phon + base.w_freq
    return replace(
        base,
        w_edit=base.w_edit / rest,
        w_phon=base.w_phon / rest,
        w_freq=base.w_freq / rest,
        w_ctx=0.0,
    )
