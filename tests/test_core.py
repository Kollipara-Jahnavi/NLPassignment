"""Unit tests that run without NLTK data (they use a tiny in-memory corpus)."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from spellchecker.candidates import damerau_levenshtein, edit_operation, edits1, phonetic_key  # noqa: E402
from spellchecker.config import Params  # noqa: E402
from spellchecker.engine import SpellEngine, load_confusion_sets  # noqa: E402
from spellchecker.lexicon import Lexicon  # noqa: E402
from spellchecker.multilingual import HI_DEVA, HI_LATN, EN, WordLanguageIdentifier  # noqa: E402
from spellchecker.results import CORRECTED, PROTECTED, UNCERTAIN  # noqa: E402
from spellchecker.tokenizer import match_case, tokenize  # noqa: E402

_CORPUS = [
    "I will receive the package today",
    "We receive many emails every morning",
    "Please send the address of the office",
    "The report is on the table",
    "There is a small park near the house",
    "Their house is near the river",
    "He is taller than his brother",
    "She went to the market this evening",
    "I will meet you here tomorrow",
    "The weather was nice yesterday",
    "I want to go to the market",
    "They are going to arrive late",
] * 20  # "to" must exceed the language-ID ambiguity count (50)
_EXTRA = ["don't", "email", "emails"]
_DOMAIN = ["kubernetes", "nlp"]


def _lexicon() -> Lexicon:
    return Lexicon.from_sentences(
        (s.split() for s in _CORPUS), extra_words=_EXTRA, domain_words=_DOMAIN
    )


class DistanceTests(unittest.TestCase):
    def test_damerau_levenshtein(self):
        self.assertEqual(damerau_levenshtein("teh", "the"), 1)  # transposition counts as one edit
        self.assertEqual(damerau_levenshtein("kitten", "sitting"), 3)
        self.assertEqual(damerau_levenshtein("", "abc"), 3)

    def test_edit_operations(self):
        self.assertEqual(edit_operation("recieve", "receive"), "transposition")
        self.assertEqual(edit_operation("hapy", "happy"), "deletion")
        self.assertEqual(edit_operation("hello", "helo"), "insertion")
        self.assertEqual(edit_operation("cat", "cut"), "substitution")
        self.assertEqual(edit_operation("abcd", "wxyz"), "multiple edits")

    def test_edits1_contains_all_operation_types(self):
        found = edits1("cat")
        self.assertIn("act", found)  # transposition
        self.assertIn("ca", found)  # deletion
        self.assertIn("cart", found)  # insertion
        self.assertIn("cut", found)  # substitution
        self.assertNotIn("cat", found)

    def test_phonetic_keys_group_similar_sounds(self):
        self.assertEqual(phonetic_key("phone"), phonetic_key("fone"))
        self.assertEqual(phonetic_key("their"), phonetic_key("thier"))
        self.assertEqual(phonetic_key("knight"), phonetic_key("nite"))
        self.assertNotEqual(phonetic_key("cat"), phonetic_key("dog"))


class TokenizerTests(unittest.TestCase):
    def test_generic_tokenizer_splits_devanagari(self):
        words = [t.text for t in tokenize("दिल्ली जा रहा हूँ")]
        self.assertNotIn("दिल्ली", words)  # the documented Task B failure

    def test_unicode_aware_tokenizer_keeps_devanagari_words(self):
        words = [t.text for t in tokenize("दिल्ली जा रहा हूँ।", unicode_aware=True)]
        self.assertEqual(words, ["दिल्ली", "जा", "रहा", "हूँ"])

    def test_sentence_boundaries_and_contractions(self):
        tokens = tokenize("I don't know. Do you?")
        self.assertEqual([t.text for t in tokens], ["I", "don't", "know", "Do", "you"])
        self.assertEqual([t.sentence for t in tokens], [0, 0, 0, 1, 1])
        self.assertTrue(tokens[3].first_in_sentence)

    def test_match_case(self):
        self.assertEqual(match_case("Teh", "the"), "The")
        self.assertEqual(match_case("TEH", "the"), "THE")
        self.assertEqual(match_case("teh", "the"), "the")


class ParamsTests(unittest.TestCase):
    def test_weights_must_sum_to_one(self):
        with self.assertRaises(ValueError):
            Params(w_edit=0.5, w_phon=0.5, w_freq=0.5, w_ctx=0.5)


class EngineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = SpellEngine(_lexicon(), Params(), confusion=load_confusion_sets())

    def test_non_word_is_corrected_with_explanation(self):
        result = self.engine.check("I will recieve the package today")
        token = next(t for t in result.tokens if t.original == "recieve")
        self.assertEqual(token.status, CORRECTED)
        self.assertEqual(token.suggestion, "receive")
        self.assertIn("swapped", token.explanation)
        self.assertEqual(result.corrected_text, "I will receive the package today")

    def test_valid_sentence_is_untouched(self):
        text = "The report is on the table"
        result = self.engine.check(text)
        self.assertEqual(result.corrected_text, text)
        self.assertEqual(result.issues, [])

    def test_acronyms_proper_nouns_and_numbers_are_protected(self):
        result = self.engine.check("The NLP team met Priya in room 4b")
        statuses = {t.original: t.status for t in result.tokens}
        self.assertEqual(statuses["NLP"], PROTECTED)
        self.assertEqual(statuses["Priya"], PROTECTED)
        self.assertEqual(statuses["4b"], PROTECTED)

    def test_domain_lexicon_term_is_not_flagged(self):
        result = self.engine.check("We deployed it on kubernetes")
        self.assertTrue(all(not t.flagged for t in result.tokens if t.original == "kubernetes"))

    def test_unrelated_gibberish_is_kept_not_force_corrected(self):
        result = self.engine.check("The qzxvwk is on the table")
        token = next(t for t in result.tokens if t.original == "qzxvwk")
        self.assertIn(token.status, (UNCERTAIN, PROTECTED))
        self.assertIn("qzxvwk", result.corrected_text)

    def test_real_word_error_uses_context(self):
        result = self.engine.check("Their is a small park near the house")
        token = result.tokens[0]
        self.assertEqual(token.status, CORRECTED)
        self.assertEqual(token.suggestion, "There")

    def test_text_limit_is_enforced(self):
        with self.assertRaises(ValueError):
            self.engine.check("a" * 6000)


class LanguageIdTests(unittest.TestCase):
    def setUp(self):
        self.lexicon = _lexicon()
        self.identifier = WordLanguageIdentifier(self.lexicon, ["kal", "hai", "kaam", "main", "to"], 0.15)

    def _labels(self, text):
        tokens = tokenize(text, unicode_aware=True)
        return dict(zip((t.text for t in tokens), self.identifier.identify(tokens)))

    def test_script_and_lexicon_labels(self):
        labels = self._labels("kal मैं market")
        self.assertEqual(labels["kal"], HI_LATN)
        self.assertEqual(labels["मैं"], HI_DEVA)
        self.assertEqual(labels["market"], EN)

    def test_ambiguous_word_follows_neighbours(self):
        # "to" is a frequent English word in the corpus and a Hindi word in the lexicon.
        self.assertEqual(self._labels("kal kaam hai to kal")["to"], HI_LATN)
        self.assertEqual(self._labels("I want to go to the market")["to"], EN)


if __name__ == "__main__":
    unittest.main()
