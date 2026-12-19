"""Builds the lexicon and engines once so the CLI and the web app share one setup."""
from __future__ import annotations

import logging
from typing import List, Optional

from .baseline import DictionaryBaseline
from .config import DATA_DIR, Params, load_params
from .engine import SpellEngine
from .lexicon import Lexicon, load_wordlist
from .multilingual import WordLanguageIdentifier

log = logging.getLogger(__name__)


def build_lexicon() -> Lexicon:
    """Prefer the NLTK Brown corpus; fall back to bundled frequency lists if it is unavailable."""
    try:
        lexicon = Lexicon.from_nltk()
    except RuntimeError as exc:
        log.warning("event=brown_unavailable fallback=symspell_frequency_lists reason=%s", exc)
        lexicon = Lexicon.from_symspell_data()
    log.info("event=lexicon_ready source=%s words=%d", lexicon.source, len(lexicon.known))
    return lexicon


def hinglish_words() -> List[str]:
    return load_wordlist(DATA_DIR / "hinglish_lexicon.txt")


def build_engine(lexicon: Lexicon, params: Optional[Params] = None, multilingual: bool = False) -> SpellEngine:
    """``multilingual=False`` reproduces the Task A application exactly."""
    params = params or load_params()
    if not multilingual:
        return SpellEngine(lexicon, params)
    identifier = WordLanguageIdentifier(lexicon, hinglish_words(), params.langid_margin)
    return SpellEngine(lexicon, params, unicode_aware=True, language_identifier=identifier)


def build_baseline(lexicon: Lexicon, unicode_aware: bool = False) -> DictionaryBaseline:
    return DictionaryBaseline(lexicon, unicode_aware)
