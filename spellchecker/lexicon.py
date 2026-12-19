"""Vocabulary, word frequencies and bigram counts.

The statistics come from the NLTK Brown corpus (about 1.1M words of mixed
American English). Brown is small and dated, which limits real-word error
detection; this is discussed as a limitation in the report.
"""
from __future__ import annotations

import gzip
import json
import logging
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set

from .config import CACHE_PATH, DATA_DIR, NLTK_DIR

log = logging.getLogger(__name__)

BOS, EOS = "<s>", "</s>"
_WORD_RE = re.compile(r"^[a-z]+(?:'[a-z]+)*$")
_CACHE_VERSION = 1
# Words seen fewer times than this in Brown are treated as noise when proposing
# corrections, but they still count as valid words (not flagged as errors).
_MIN_POOL_COUNT = 2
# Frequency credited to curated words that Brown never saw (domain/extra lists).
_CURATED_FREQ = 20


def load_wordlist(path: Path) -> List[str]:
    """Read one lower-cased word per line; ``#`` starts a comment."""
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise FileNotFoundError(f"Cannot read word list {path}: {exc}") from exc
    words = []
    for line in lines:
        word = line.split("#", 1)[0].strip().lower()
        if word:
            words.append(word)
    return words


class Lexicon:
    """Holds counts and the derived word sets used by the checker."""

    def __init__(
        self,
        unigrams: Counter,
        bigrams: Dict[str, Counter],
        dictionary_words: Iterable[str] = (),
        extra_words: Iterable[str] = (),
        domain_words: Iterable[str] = (),
    ) -> None:
        self.uni = unigrams
        self.bi = bigrams
        self.total = sum(unigrams.values())
        self.vocab_size = len(unigrams) + 1
        frequent = {w for w, c in unigrams.items() if c >= _MIN_POOL_COUNT and _WORD_RE.match(w)}
        extra = {w.replace("’", "'") for w in extra_words}
        self.domain: Set[str] = {w.replace("’", "'") for w in domain_words}
        # base_known = what a conventional dictionary would accept (used by the baseline).
        self.base_known: Set[str] = (
            frequent | extra | {w for w in dictionary_words if _WORD_RE.match(w)}
            | {w for w, c in unigrams.items() if _WORD_RE.match(w) and c >= 1 and w not in (BOS, EOS)}
        )
        self.known: Set[str] = self.base_known | self.domain
        self.pool: Set[str] = frequent | extra | self.domain
        self.max_freq = max([c for w, c in unigrams.items() if w not in (BOS, EOS)] or [1])
        self._phonetic_index: Optional[Dict[str, List[str]]] = None
        self.source = "unspecified"  # which corpus the counts came from; recorded in the report

    # -- construction ---------------------------------------------------------------
    @classmethod
    def from_sentences(cls, sentences: Iterable[Sequence[str]], **kwargs) -> "Lexicon":
        unigrams: Counter = Counter()
        bigrams: Dict[str, Counter] = defaultdict(Counter)
        for sentence in sentences:
            words = [BOS] + [w for w in (t.lower() for t in sentence) if _WORD_RE.match(w)] + [EOS]
            unigrams.update(words)
            for left, right in zip(words, words[1:]):
                bigrams[left][right] += 1
        return cls(unigrams, bigrams, **kwargs)

    @classmethod
    def from_nltk(cls, use_cache: bool = True) -> "Lexicon":
        """Build from Brown (cached) plus the curated word lists in ``data/``."""
        extra = load_wordlist(DATA_DIR / "extra_vocab.txt")
        domain = load_wordlist(DATA_DIR / "domain_lexicon.txt")
        cached = _read_cache() if use_cache else None
        if cached is None:
            cached = _build_from_nltk()
            _write_cache(cached)
        unigrams = Counter(cached["unigrams"])
        bigrams = {left: Counter(rights) for left, rights in cached["bigrams"].items()}
        for word in extra + domain:
            unigrams.setdefault(word, _CURATED_FREQ)
        lexicon = cls(unigrams, bigrams, cached["dictionary_words"], extra, domain)
        lexicon.source = "NLTK Brown corpus"
        return lexicon

    @classmethod
    def from_frequency_files(cls, unigram_path: Path, bigram_path: Path) -> "Lexicon":
        """Build from plain ``word count`` / ``word1 word2 count`` files.

        Used when the NLTK corpora cannot be downloaded (blocked network). Only the
        counts are taken; all spell-checking logic stays in this project.
        """
        unigrams: Counter = Counter()
        bigrams: Dict[str, Counter] = defaultdict(Counter)
        try:
            for line in unigram_path.read_text(encoding="utf-8").splitlines():
                parts = line.split()
                if len(parts) == 2 and parts[1].isdigit() and _WORD_RE.match(parts[0]):
                    unigrams[parts[0]] += int(parts[1])
            for line in bigram_path.read_text(encoding="utf-8").splitlines():
                parts = line.split()
                if len(parts) == 3 and parts[2].isdigit() and _WORD_RE.match(parts[0]) and _WORD_RE.match(parts[1]):
                    bigrams[parts[0]][parts[1]] += int(parts[2])
        except OSError as exc:
            raise RuntimeError(f"Cannot read frequency files {unigram_path}, {bigram_path}: {exc}") from exc
        if not unigrams:
            raise RuntimeError(f"No usable word counts found in {unigram_path}")
        extra = load_wordlist(DATA_DIR / "extra_vocab.txt")
        domain = load_wordlist(DATA_DIR / "domain_lexicon.txt")
        for word in extra + domain:
            unigrams.setdefault(word, _CURATED_FREQ)
        lexicon = cls(unigrams, dict(bigrams), (), extra, domain)
        lexicon.source = f"frequency files ({unigram_path.name}, {bigram_path.name})"
        return lexicon

    @classmethod
    def from_symspell_data(cls) -> "Lexicon":
        """Fallback source: the frequency lists bundled with the ``symspellpy`` package."""
        try:
            import symspellpy
        except ImportError as exc:
            raise RuntimeError(
                "No corpus available: NLTK Brown is missing and 'symspellpy' is not installed. "
                "Run: python -m pip install symspellpy"
            ) from exc
        base = Path(symspellpy.__file__).resolve().parent
        return cls.from_frequency_files(
            base / "frequency_dictionary_en_82_765.txt", base / "frequency_bigramdictionary_en_243_342.txt"
        )

    # -- queries --------------------------------------------------------------------
    def is_known(self, word: str) -> bool:
        return word in self.known

    def freq(self, word: str) -> int:
        return self.uni.get(word, 0)

    @property
    def phonetic_index(self) -> Dict[str, List[str]]:
        """Map phonetic key -> pool words, most frequent first (built on first use)."""
        if self._phonetic_index is None:
            from .candidates import phonetic_key  # local import: candidates imports Lexicon

            index: Dict[str, List[str]] = defaultdict(list)
            for word in sorted(self.pool, key=lambda w: -self.freq(w)):
                index[phonetic_key(word)].append(word)
            self._phonetic_index = dict(index)
        return self._phonetic_index


def _build_from_nltk() -> dict:
    try:
        import nltk
        from nltk.corpus import brown
    except ImportError as exc:
        raise RuntimeError("NLTK is not installed. Run: pip install -r requirements.txt") from exc
    nltk.data.path.insert(0, str(NLTK_DIR))
    try:
        sentences = list(brown.sents())
    except LookupError as exc:
        raise RuntimeError("Brown corpus not found. Run: python setup_resources.py") from exc
    unigrams: Counter = Counter()
    bigrams: Dict[str, Counter] = defaultdict(Counter)
    for sentence in sentences:
        words = [BOS] + [w for w in (t.lower() for t in sentence) if _WORD_RE.match(w)] + [EOS]
        unigrams.update(words)
        for left, right in zip(words, words[1:]):
            bigrams[left][right] += 1
    dictionary_words: List[str] = []
    try:
        from nltk.corpus import words as nltk_words

        dictionary_words = [w for w in nltk_words.words() if w.islower()]
    except LookupError:
        log.warning("event=words_corpus_missing detail=%s", "NLTK 'words' not found; continuing with Brown only")
    return {
        "version": _CACHE_VERSION,
        "unigrams": dict(unigrams),
        "bigrams": {left: dict(rights) for left, rights in bigrams.items()},
        "dictionary_words": dictionary_words,
    }


def _read_cache() -> Optional[dict]:
    if not CACHE_PATH.exists():
        return None
    try:
        with gzip.open(CACHE_PATH, "rt", encoding="utf-8") as fh:
            data = json.load(fh)
    except (OSError, json.JSONDecodeError) as exc:
        log.warning("event=lexicon_cache_unreadable path=%s error=%s", CACHE_PATH, exc)
        return None
    return data if data.get("version") == _CACHE_VERSION else None


def _write_cache(data: dict) -> None:
    try:
        CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(CACHE_PATH, "wt", encoding="utf-8") as fh:
            json.dump(data, fh)
    except OSError as exc:
        # A missing cache only costs start-up time, so do not fail the run.
        log.warning("event=lexicon_cache_write_failed path=%s error=%s", CACHE_PATH, exc)
