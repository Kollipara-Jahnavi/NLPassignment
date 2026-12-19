"""Hold-out check for the character-level language model used in Task B.

Trains on 80% of the Romanised-Hindi words and a sample of English words, then
measures how many unseen Hindi words are recognised and how many unseen English
words are wrongly labelled Hindi, for bigram and trigram models.

Run:  python experiments/langid_holdout.py
"""
from __future__ import annotations

import math
import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from spellchecker.config import DATA_DIR, RESULTS_DIR  # noqa: E402
from spellchecker.lexicon import load_wordlist  # noqa: E402

ENGLISH_SOURCE = Path("/usr/share/dict/words")
SEED = 1
ENGLISH_TRAIN, ENGLISH_TEST = 30000, 2000
MARGINS = (0.0, 0.15, 0.3)


class _NGramModel:
    def __init__(self, words, n: int) -> None:
        self.n = n
        self.counts: Counter = Counter()
        for word in words:
            self.counts.update(self._grams(word))
        self.total = sum(self.counts.values())
        self.space = 27 ** n

    def _grams(self, word: str):
        padded = "^" * (self.n - 1) + word + "$"
        return [padded[i:i + self.n] for i in range(len(padded) - self.n + 1)]

    def avg_log_prob(self, word: str) -> float:
        grams = self._grams(word)
        return sum(math.log((self.counts[g] + 0.5) / (self.total + 0.5 * self.space)) for g in grams) / len(grams)


def main() -> int:
    if not ENGLISH_SOURCE.exists():
        print(f"Error: {ENGLISH_SOURCE} not found; this check needs an English word list.", file=sys.stderr)
        return 1
    rng = random.Random(SEED)
    hindi = sorted(set(load_wordlist(DATA_DIR / "hinglish_lexicon.txt")))
    english = [w.strip().lower() for w in ENGLISH_SOURCE.read_text(encoding="utf-8", errors="ignore").splitlines()
               if w.strip().isalpha() and w.strip().islower() and 3 <= len(w.strip()) <= 10]
    rng.shuffle(hindi)
    rng.shuffle(english)
    cut = int(0.8 * len(hindi))
    hindi_train, hindi_test = hindi[:cut], hindi[cut:]
    english_train, english_test = english[:ENGLISH_TRAIN], english[ENGLISH_TRAIN:ENGLISH_TRAIN + ENGLISH_TEST]

    lines = [
        "## Character n-gram language ID: hold-out check",
        f"Hindi: {len(hindi_train)} train / {len(hindi_test)} test words. English: {len(english_train)} train / "
        f"{len(english_test)} test words. Seed {SEED}.", "",
        "| n-gram | margin | Hindi words recognised | English words mislabelled as Hindi |", "|---|---|---|---|",
    ]
    for n in (2, 3):
        hi_model, en_model = _NGramModel(hindi_train, n), _NGramModel(english_train, n)
        for margin in MARGINS:
            diff = lambda w: hi_model.avg_log_prob(w) - en_model.avg_log_prob(w)  # noqa: E731
            recall = sum(diff(w) >= margin for w in hindi_test) / len(hindi_test)
            false_rate = sum(diff(w) >= margin for w in english_test) / len(english_test)
            lines.append(f"| {n} | {margin} | {recall:.2f} | {false_rate:.2f} |")
    text = "\n".join(lines)
    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "langid_holdout.md").write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
