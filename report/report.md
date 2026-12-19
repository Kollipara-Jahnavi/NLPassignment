# Intelligent Context-Aware Spell Checker

**NLP Applications — Assignment 1 (PS6) · Group 39**

| Name | BITS ID | Institute e-mail | Main contribution |
|---|---|---|---|
| Jayant Kumar Samal | 2025aa05850 | 2025aa05850@wilp.bits-pilani.ac.in | _group to confirm_ |
| Jandyala Sasanka | 2025aa05970 | 2025aa05970@wilp.bits-pilani.ac.in | _group to confirm_ |
| Jahnavi Kollipara | 2025ab05120 | 2025ab05120@wilp.bits-pilani.ac.in | Independent product testing, comparative evaluation, failure analysis, Codespaces resource configuration and documentation |
| Chaitra P | 2025ab05200 | 2025ab05200@wilp.bits-pilani.ac.in | Built the initial implementation of the spell checker, evaluation code and datasets (with the AI coding assistant, see statement below); set up the project in the Prayogshala lab and ran the application, the unit tests and both evaluations there; took the lab screenshots; carried out the Microsoft Word part of the product comparison |

_AI assistance statement:_ the starter code, datasets and first draft of this report were prepared with an AI coding assistant (Claude Code). All members reviewed and ran the code. _Group: edit or remove this line according to the course policy on AI use._

## 1. Objective

Conventional spell checkers look words up in a dictionary. They miss valid words used in the wrong place ("their is a park"), cannot choose between equally plausible corrections ("ake" → bake, make, take), and wrongly "correct" names, acronyms and domain terms. Task A builds a web-based checker that **detects** non-word and real-word errors, **generates** several candidates, **ranks** them using lexical and contextual evidence, **explains** each suggestion, and **keeps the original word when evidence is weak**. Task B asks what happens when the same tool meets Hindi–English text, identifies why it fails, adds a lightweight fix and proposes a multilingual architecture.

All numbers below are produced by `python cli.py eval-en --multilingual`, `python cli.py eval-hi` and `python cli.py tune`, and are inserted into this report automatically by `build_submission.py`.

## 2. Task A — Method

### 2.1 Resources

- **Statistics:** NLTK Brown corpus ({{lex:tokens}} word tokens) for word frequencies and bigram counts. The NLTK `words` list is added to the dictionary of valid words, which prevents rare real words from being flagged (the cost of this choice is discussed in section 5).
- **Curated lists** (`data/`): domain lexicon (technology/NLP terms), extra vocabulary (contractions, modern words), 34 confusion sets (their/there/they're, then/than, affect/effect, …).
- **Environment:** the application was set up and executed in the BITS Prayogshala virtual lab (Python 3.13.9, fresh virtual environment). The dependencies, language resources (NLTK Brown and words) and datasets were configured there, and the web application, the 18 unit tests and both evaluations were run in the lab (section 10, Figures 1 to 9). Setup steps are in section 9 and the README.

### 2.2 Pipeline

1. **Tokenisation.** A regular-expression tokeniser that keeps contractions together and records character offsets and sentence boundaries (. ? ! and the Hindi danda).
2. **Protection rules** (minimise unnecessary corrections). A token is *not* checked if it contains digits or symbols, is written in capitals (acronym), is capitalised in mid-sentence and not in the dictionary (proper noun), or is in the domain lexicon. A capitalised sentence-initial unknown word needs stronger evidence and is otherwise treated as a name.
3. **Non-word errors.** A token not in the dictionary gets candidates from three sources: (a) all words within edit distance 1 (insertion, deletion, substitution, **transposition**), falling back to distance 2 when none exist; (b) words that share a phonetic key (a simplified Metaphone code) and are within Damerau–Levenshtein distance 3; (c) restriction to dictionary words. Each candidate is labelled with the error type it explains, which is used in the explanation text.
4. **Real-word errors.** For a valid word that belongs to a confusion set, the bigram language model compares the word with each alternative in its context: `gain = log P(alt in context) − log P(word in context)`. The word is replaced if `gain ≥ realword_margin`, flagged for confirmation if `gain ≥ realword_margin / 2`, and left alone otherwise.
5. **Ranking.** `score = w_edit·edit + w_phon·phonetic + w_freq·frequency + w_ctx·context`, where *edit* = 1 − distance / max length, *phonetic* = similarity of the phonetic keys, *frequency* = log-scaled corpus count, and *context* = the candidate's share of a softmax over bigram log-probabilities with its neighbours. When there is a single candidate or no neighbours, context is neutral (0.5) because it cannot discriminate.
6. **Decision and abstention.** A candidate is applied automatically only if its score reaches `accept_threshold`, it leads the runner-up by `margin`, it is at most 2 edits away, and the word has at least 3 letters. Otherwise the original is **kept** and the word is marked "uncertain" so the user decides. Two passes are made so that, in a sentence with several errors, corrections found in the first pass improve the context of the second.
7. **Explanation.** Every suggestion is accompanied by a sentence stating the edit type, whether it sounds alike, the context it fits and the scores (see the screenshots).

### 2.3 Why these ranking signals, and how the parameters were chosen

Edit distance models typing slips; the phonetic key models "spelled as it sounds" errors that are many edits away; the frequency prior prefers common words; the bigram context is the only signal that separates candidates that look equally plausible in isolation. The weights and thresholds were **not** set by hand: they were found by grid search over {{tune:grid}} settings on a separate **development set** of 24 sentences (`data/english_dev.csv`) that is disjoint from the test set. The objective is correction accuracy minus twice the false-correction rate (changing a correct word is worse than missing a typo).

{{include:results/tuning_summary.md}}

Two honest observations. First, the optimum is flat: {{tune:plateau}} of {{tune:grid}} settings lie within 0.02 of the best, and the dev set is small, so the exact values are indicative rather than definitive. Second, the search chose a **low context weight (0.2)** and **zero frequency weight** for ranking non-word candidates, which is not what we expected; section 4 shows what that means for the claim that context helps.

## 3. Task A — Evaluation design

- **Test set:** `data/english_eval.csv`, 44 sentences in six categories: non-word errors, real-word errors, multiple errors per sentence, proper nouns/domain terms, ambiguous candidates, and correct sentences. Each row has the input, the expected output and a category. The group wrote the sentences; the tuning only used the separate dev set.
- **Baseline:** a conventional dictionary + edit-distance checker (Norvig style): any word missing from the dictionary is replaced by the most frequent dictionary word within edit distance 1 (else 2). It uses the same tokeniser and dictionary but has no context, no protection rules, no domain lexicon and no abstention.
- **Unit of evaluation:** the word token. Input and expected sentences must have the same number of words so tokens align one-to-one (checked automatically).
- **Metric definitions** (computed in `spellchecker/evaluation.py`):
  - *gold error* = token whose input form differs from the expected form; *flagged* = the checker corrected it or marked it uncertain.
  - **Precision** = TP / (TP + FP), **Recall** = TP / (TP + FN), **F1** = 2PR / (P + R), where TP = flagged gold error, FP = flagged correct token, FN = unflagged gold error.
  - **Correction accuracy** = gold errors whose final output equals the expected word ÷ gold errors.
  - **False-correction rate** = correct tokens whose output was changed ÷ correct tokens.
  - **Sentence accuracy** = sentences whose every token equals the expected token.

## 4. Task A — Results

{{include:results/english_results.md}}

**Reading the table.**

- The proposed checker beats the baseline on every aggregate metric: F1 {{en:full:F1}} vs {{en:base:F1}}, correction accuracy {{en:full:CA}} vs {{en:base:CA}}, sentence accuracy {{en:full:SA}} vs {{en:base:SA}}, and a lower false-correction rate ({{en:full:FCR}} vs {{en:base:FCR}}).
- **Where the gain comes from.** The ablation rows isolate it. Removing the real-word check drops recall from {{en:full:R}} to {{en:norw:R}} and correction accuracy from {{en:full:CA}} to {{en:norw:CA}}; the baseline gets 0 of 8 real-word errors, the proposed system 7 of 8. Protection rules remove most of the baseline's false corrections on names ("Priya" → "Price", "Pune" → "June", "Infosys" → "Informs").
- **Context in ranking did not help on this data.** Removing the context term from candidate ranking leaves the results essentially unchanged (F1 {{en:noctx:F1}}, correction accuracy {{en:noctx:CA}}). This matches the tuner's choice of a low context weight. Context therefore earns its place through real-word detection, not through ranking non-word candidates, in this small test set. We do not claim more than that.
- **Caveats.** The test set has 44 sentences and 46 error tokens; one token changes a rate by about 2 points, so differences of a few points between the proposed variants are within noise. The sentences were written by the group, not sampled from real users.

## 5. Task A — Failure analysis

The proposed system produced 16 failing tokens on the test set (the baseline: 34). The full lists are in `results/english_failures_proposed.csv` and `results/english_failures_baseline.csv`; the "likely cause" column in those files is an automatic first guess, and the causes below were checked by hand against the scores. These results are the first and only evaluation of the tuned system on the test set; we did not change the system afterwards to improve them.

**Failure 1 — "Teh quick brwon fox" : "Teh" is left unchanged (missed error).** The correct candidate "the" scored 0.631, just below the 0.65 needed for a capitalised sentence-initial word (0.55 + 0.10 extra caution against names). The score was low because the simplified phonetic key encodes "the" as `0` (the *th* sound) but "teh" as `t`, so the phonetic signal gave no help for a transposed digraph. Cause: **candidate scoring** (phonetic key design) combined with a conservative rule that is right for names but wrong here.

**Failure 2 — "lazy dgo" → "do" instead of "dog" (wrong correction).** Both "do" and "dog" are one edit away. "dog" is the better phonetic match (same key `dk`), but the tuned weights put little on phonetics. Brown contains "lazy" only 9 times and neither the bigram "lazy do" nor "lazy dog", so the context model backs off to plain word frequency, and "do" (1,363 occurrences) is far more frequent than "dog" (75). The context component gave "do" 49% and "dog" 5%. Cause: **sparse language-model statistics** from a small, dated corpus: when the bigram is unseen, "context" collapses into a frequency prior that favours the commoner word.

**Failure 3 — "wether", "ake", "dont" (and "Pleas", "fil") are not flagged (missed errors).** These are typos of whether, bake, don't, please and file, but each is also a real entry in the dictionary: "wether" (a castrated ram), "ake", "dont" and "fil" appear in the NLTK `words` list or as rare Brown tokens. Because they are "valid", the non-word detector never looks at them, and none belongs to a confusion set, so the real-word detector skips them too. Cause: **vocabulary limitation** — a permissive dictionary hides typos. It is the price of the choice made to avoid flagging legitimate rare words, and it is the main limit on recall.

**Failure 4 — "Dr. Sharma prescribed…" : "Sharma" → "Sherman" (false correction).** The full stop after "Dr" is treated as a sentence boundary, so "Sharma" is handled as a sentence-initial word and receives only a small extra caution (+0.10) instead of the mid-sentence proper-noun protection. "Sherman" then scores 0.69 and wins. A similar thing happens to "Rahul" → "Raoul" at the start of "Rahul works at Infosys". Cause: **tokenisation / sentence segmentation** (abbreviation period) and weak protection for unfamiliar names.

**Failure 5 — "they're" → "their" in a correct sentence (false correction).** Contractions are rare in Brown (1960s American text): "they're" occurs 65 times against 2,669 for "their". In the context "and ___ proud" the bigram model therefore finds "their" about 28 times more likely than "they're", which exceeds the real-word margin of 2. Cause: **contextual representation** — a language model trained on text that is not representative of the target writing.

**Failure 6 — "user's" → "users" (false correction) and "sad" for "said" (missed).** Possessives such as "user's" are not in the vocabulary, so a correct form is treated as a typo; and "sad" is a valid word that is in no confusion set, so the real-word detector has no alternative to compare. Cause: **vocabulary / candidate generation** — the real-word detector only reasons about the words we listed in advance.

**What these have in common.** Most failures come from the *knowledge sources* (a small dated corpus, a permissive dictionary, fixed confusion sets) rather than from the ranking formula. They are also where an improved version should start (section 8.3).

## 6. Task B — Experimental investigation

### 6.1 Dataset

`data/hindi_eval.csv` has 27 sentences with Hindi as the second language: pure Devanagari, Hindi–English code-mixed sentences in Roman script, mixed-script sentences, transliteration variants (nahin/nahi, me/mein, wo/woh), ambiguous words that are valid in both languages (**to** = तो, **main** = मैं, **is** = इस, **the** = थे, **par**, **bas**) and correct sentences that must remain unchanged. Four sentences contain an English typo inside Hinglish ("reprot", "schedual", "feedbak", "plese"); the expected output corrects only those. Hindi spelling itself is not corrected: we only test that Hindi words are left alone. _Group: have a fluent Hindi reader verify the sentences and labels before submission._

### 6.2 Running the Task A application unchanged

{{include:results/multilingual_results.md}}

Without any multilingual change, only {{hi:A:precision}} of the flags were correct and {{hi:A:FCR}} of the correct tokens were altered: the application treated almost every Hindi word as a misspelling. The same recall (all {{hi:A:gold_errors}} English typos fixed) was reached by also destroying most correct text, so precision is the telling number.

### 6.3 Failure analysis by cause

In the unchanged application, {{count_total:hindi_failures_before}} tokens failed (`results/hindi_failures_before.csv`). The automatic first-guess classification (to be confirmed by hand) gives:

| Cause | Tokens | What happens |
|---|---|---|
| **Tokenisation** | {{count:hindi_failures_before:tokenization}} | The generic `\w+` tokeniser does not treat Devanagari vowel signs as letters, so "दिल्ली" becomes the fragments "द", "ल", "ल". Fragments are non-words and are flagged. Verified in the unit tests. |
| **Vocabulary limitation** | {{count:hindi_failures_before:vocabulary limitation}} | Romanised Hindi ("kal", "ghar", "uspe") is absent from an English dictionary, so each word is flagged, and several get "corrected" into unrelated English words. |
| **Language identification** | (underlies both) | Nothing decides which language a word belongs to, so the English checker is applied to everything. |
| **Candidate generation / ranking / context** | secondary | The corrections proposed for Hindi words are unrelated English words with weak evidence; and the context model is English-only, so it cannot recognise "to" in "Woh to kal aayega" as Hindi (तो). |


#### Refined Hindi failure-cause audit

An independent audit compared the character spans of
flagged Devanagari tokens from the original application
with those produced by the Unicode-aware tokenizer.

| Refined failure cause | Count |
|---|---:|
| Devanagari word fragmentation | 45 |
| Intact Devanagari words incorrectly flagged | 12 |
| Romanized Hindi vocabulary and language-identification limitations | 48 |
| Total | 105 |

The original automatic classification attributed all 57
Devanagari-related cases to tokenization. However, 12 of
these tokens were intact Hindi words, including kal
(Devanagari: कल), which were unnecessarily flagged.

This distinction demonstrates that Unicode-aware
tokenization alone cannot resolve all multilingual failures.
Language identification and vocabulary coverage are also
necessary.

Two failures remain after the multilingual enhancement:

- H11: uspe is incorrectly classified as English and
  corrected to usp.
- H21: jeet is flagged as uncertain but retained because
  its language cannot be confidently determined.

The second case demonstrates successful abstention despite
an unnecessary flag.

Both words are absent from the current Hinglish lexicon.
Adding broader vocabulary coverage and improving word-level
language identification are potential enhancements.

This audit refines the interpretation of the existing
failure cases without modifying the test dataset or the
original evaluation metrics.

Reproduction: python -m experiments.hindi_failure_audit

### 6.4 The enhancement

Three lightweight changes, each evaluated separately (rows A, B, C in the table):

- **B — Unicode-aware tokeniser.** Keeps Devanagari words whole and treats the danda "।" as a sentence end.
- **C — Word-level language identification** (`spellchecker/multilingual.py`). Every token is labelled English, Romanised Hindi, Devanagari or unknown by: (a) Devanagari script; (b) lookup in a 404-word Romanised-Hindi lexicon versus the English dictionary; (c) for words in both lexicons (to, is, me, do, the, main …) a **vote of the language of neighbours within two words**, because the surrounding words decide; (d) for words in neither, a **character-bigram naive-Bayes** score trained on the two word lists, otherwise "unknown". Hindi labels are passed through untouched; "unknown" words are flagged but never auto-corrected.
- We chose character *bigrams* over trigrams after a hold-out check (`experiments/langid_holdout.py`, results in `results/langid_holdout.md`): train on 80% of the 404 Romanised-Hindi words, test on the other 20% and on 2,000 English dictionary words. With so little Hindi data trigrams are too sparse (57% of unseen Hinglish words recognised, against 72% for bigrams, at about 4% of English words mislabelled).

### 6.5 Results after the enhancement

On the Hindi/Hinglish set the false-correction rate fell from {{hi:A:FCR}} to {{hi:C:FCR}}, precision rose from {{hi:A:precision}} to {{hi:C:precision}}, and sentence accuracy from {{hi:A:SA}} to {{hi:C:SA}}, with all English typos still corrected. The tokeniser fix alone (row B) did not help (false-correction rate {{hi:B:FCR}}): fixing tokens only exposes whole Hindi words that the English checker then flags, which shows that language identification is the change that matters. Two failures remain: "uspe" (a Hinglish word missing from the lexicon, mistaken for an English typo and "corrected" to "usp") and "jeet" (flagged, original kept).

**Does it harm the English checker?** Yes, in a measurable way (same English test set as Task A):

| Metric | Task A | With enhancement |
|---|---|---|
| Precision | {{en:full:P}} | {{en:ml:P}} |
| Recall | {{en:full:R}} | {{en:ml:R}} |
| Correction accuracy | {{en:full:CA}} | {{en:ml:CA}} |
| False-correction rate | {{en:full:FCR}} | {{en:ml:FCR}} |

Eight tokens changed. Three were **improvements**: "Rahul" and "Sharma" are now protected as Hindi/Indian names, and "user's" is no longer turned into "users". One was neutral: "dgo" was wrongly corrected to "do" before and is now only flagged. Four were **losses**: the character model labels the English typos "hapy" and "pakage" as Romanised Hindi (so they are skipped), "hotl" becomes "unknown" (flagged, not corrected), and "emial" became "emile" as an indirect side effect: protecting the neighbouring "user's" removed the context that had favoured "email". The four losses account exactly for the drop in correct fixes (36 to 32 of 46). The trade is therefore **fewer wrong changes (false-correction rate {{en:full:FCR}} → {{en:ml:FCR}}) at the cost of missed English typos (correction accuracy {{en:full:CA}} → {{en:ml:CA}})**. That is acceptable for a customer-communication setting where a wrong automatic change is worse than a missed typo, but it is a real cost.

### 6.6 Threats to validity

The Hindi lexicon and the test sentences were written by the same group (the lexicon was compiled from everyday usage, not from the test sentences, but the overlap in vocabulary is natural), the test set has only 27 sentences, and the language-identification thresholds were not tuned on a separate Hindi development set. The size of the improvement should therefore be read as an upper bound; the *direction* is clear because the failures before the change (tokeniser fragments, Hindi words flagged as English) are structural.

## 7. Task B — Design for multilingual and code-mixed text

### 7.1 Proposed architecture

{{svg:report/architecture.svg}}

The workflow in the figure is what the prototype implements for English and Hindi–English, extended to the cases it does not yet handle.

### 7.2 How the design answers the required questions

**(a) Language of individual words when sentence-level identification is insufficient.** The prototype labels words, not sentences: script → lexicon membership → neighbour vote for words valid in both languages → character n-gram score for unseen words → "unknown". Experimentally (6.5) this is what removed the false corrections; a sentence-level label would have mislabelled every code-mixed sentence as one language.

**(b) Candidates and ranking when a word belongs to several languages.** Candidates are generated per language, from that language's lexicon, and the final score multiplies the spelling score by the probability that the word is in that language. When a token is a valid word in both languages the prototype does not guess: it resolves the word from its neighbours, and a word that resolves to Hindi is protected, not corrected ("to", "main", "is", "the" in the Hindi evaluation sentences all stayed unchanged after the enhancement). Generating candidates in several languages and weighting them by language probability is the proposed extension and is not implemented.

**(c) Context to separate real errors from valid foreign words.** The neighbour vote supplies language context; the bigram model supplies word context but, as failure 5 shows, it is only as good as its training text, so it should be trained per language and, for mixed text, on code-mixed data. The prototype uses context for language choice and English-only context for English.

**(d) Languages with limited dictionaries or pretrained resources.** Start from what is cheap: a word list of a few hundred to a few thousand frequent words is enough for the lexicon and character model (our 404-word list reached about 72% recall on unseen Hinglish words at about 4% English false positives in the hold-out check above, with `/usr/share/dict/words` as the English side). Beyond that, use transfer from a multilingual encoder, add words the user confirms ("add to dictionary") as new training data, and fall back to *not correcting* when no lexicon exists.

**(e) When to avoid automatic correction and ask the user.** (1) the word's language is unknown; (2) the word is valid in both languages; (3) the best candidate's score is below the threshold or leads the runner-up by less than the margin; (4) the best candidate is more than two edits away or the word is very short; (5) a capitalised word, number, code or acronym; (6) a sentence-initial unknown word (probably a name). In the prototype, cases 1, 3, 4 and 6 produce an "uncertain" suggestion with the original kept.

### 7.3 Comparison of alternative approaches

| | **A. Lexicon + word-level language ID + n-gram context (selected)** | **B. Multilingual pretrained model (e.g. XLM-R masked-LM scoring, or a byte-level seq2seq corrector)** |
|---|---|---|
| Correction accuracy | Good on frequent words; limited by lexicon coverage and the training text (failures 2, 3, 5) | Potentially better on real-word and contextual errors; handles unseen words and code-mixing better |
| Compute | Milliseconds per sentence on a CPU; the lexicon and counts fit in tens of MB | A 270M-parameter model (XLM-R base) needs hundreds of MB and is slow without a GPU; scoring every candidate multiplies the cost |
| Language-resource availability | Needs only word lists (hundreds of words) per language | Needs a language the model was pretrained on; weak for transliterated (Romanised) text, which is rare in pretraining data |
| Scalability to new languages | Add a lexicon + small character model per language; each is independent | One model covers many languages, but quality varies and fine-tuning needs labelled error data we do not have |
| Explainability | Every decision can be explained from scores (as the UI does) | Hard to explain why a candidate was chosen |

**Choice.** The organisation has limited compute and no annotated data for every language, and wrong automatic changes are costly. Approach A satisfies those constraints and was validated experimentally; approach B was *not* implemented or measured in this work, so our comparison for it is a reasoned estimate, not a result. A sensible next step is a hybrid: A as the fast first stage, B used only to re-rank the few candidates where A abstains.

### 7.4 Evaluation of existing products

#### Experimental methodology

Eight sentences from the Hindi/Hinglish evaluation dataset
were independently tested using the free LanguageTool online
spell checker on 19 December 2026, in English (US) mode.
The sentences were entered individually. Detected spelling
errors, recommended replacements, unnecessary suggestions,
and processing failures were recorded.

#### LanguageTool experimental results

| Test ID | Expected correction | Observed result | Outcome |
|---|---|---|---|
| H7 | reprot to report | report suggested | Correct |
| H8 | schedual to schedule | schedule suggested | Correct |
| H11 | feedbak to feedback | feedback suggested | Correct |
| H12 | plese to please | please suggested | Correct |
| H13 | No change | Unsupported-language error | Not processed |
| H18 | No change | No errors found | Correct |
| H20 | No change | No errors found | Correct |
| H26 | No change | No errors found | Correct |

#### Quantitative observations

| Evaluation criterion | Result |
|---|---|
| Labelled English spelling errors detected | 4/4 (100%) |
| Correct first recommendations | 4/4 (100%) |
| Unnecessary spelling flags on processed sentences | 0 |
| Correct Romanized sentences without suggestions | 3/3 |
| Sentence processing coverage | 7/8 (87.5%) |

#### Critical analysis

LanguageTool demonstrated strong performance on the tested
Romanized Hindi-English sentences, correctly identifying
all four English spelling errors without unnecessary
spelling suggestions.

However, the Devanagari-English mixed-script sentence
H13 returned an unsupported-language error. This indicates
a limitation in mixed-script processing under the tested
configuration. The sentence was therefore excluded from
successful-processing metrics rather than being counted
as a correct no-change prediction.

The experiment evaluates English spelling recommendations
within code-mixed text. It does not establish general
Hindi spelling-correction accuracy or reveal the internal
language identification mechanism of LanguageTool.

The dataset is small, so these findings should not be
generalized to all multilingual customer communications.

#### Microsoft Word comparison

The Microsoft Word results must be consolidated using the
same eight input sentences before the final two-product
comparison is completed.

Detailed observations are recorded in
product_testing/product_comparison_template.csv.

LanguageTool resource: https://languagetool.org/spellchecking-english


#### Common-subset comparison

The enhanced application was independently evaluated in
GitHub Codespaces using the same eight sentences tested
with LanguageTool. All four labelled English spelling
errors were correctly repaired.

| Metric | Proposed application | LanguageTool |
|---|---:|---:|
| English errors detected | 4/4 | 4/4 |
| Correct replacements/recommendations | 4/4 | 4/4 |
| Detection precision | 0.800 | 1.000 |
| Detection recall | 1.000 | 1.000 |
| F1-score | 0.889 | 1.000 |
| Unnecessary spelling flags | 1 | 0 |
| Processing coverage | 100% | 87.5% |

LanguageTool detection metrics are conditional on its
successfully processed sentences and displayed recommendations.

The proposed application successfully processed the
Devanagari-English sentence H13, for which LanguageTool
returned an unsupported-language error.

However, in H11, the proposed application incorrectly
changed the valid Romanized Hindi word uspe to usp,
while LanguageTool preserved the original Hindi word.

The results demonstrate a trade-off between mixed-script
processing coverage and correction precision. Additional
language-identification safeguards and conservative
correction thresholds could reduce false corrections.

The proposed application achieved a false-correction
rate of 1/52 (1.92%) and sentence accuracy of 7/8 (87.5%)
on this common subset.

These results are preliminary because the subset contains
only eight sentences and four labelled spelling errors.

Detailed results: product_testing/proposed_common_subset.csv


#### Experimental evidence from LanguageTool

![Correct English spelling recommendation for H11.](screenshots/languagetool/H11.png)

![Unsupported-language failure for H13.](screenshots/languagetool/H13.png)

All eight experimental screenshots are available in
report/screenshots/languagetool.


#### Experimental evidence from the proposed application

![H7: Successful correction of reprot.](screenshots/proposed_app/H7.png)

![H11: Unnecessary correction of the valid Hindi word uspe.](screenshots/proposed_app/H11.png)

![H13: Successful mixed-script processing.](screenshots/proposed_app/H13.png)

## 8. Limitations and next steps

1. **Small, group-authored datasets** (44 English, 27 Hindi sentences, plus a 24-sentence dev set). Results show direction, not precise rates.
2. **Knowledge sources.** Brown is small and dated; the dictionary is both too permissive (typos that are rare words) and incomplete (possessives). Using a larger modern corpus, a curated frequency dictionary and a possessive rule would address failures 2, 3, 5 and 6.
3. **Next iteration (not applied to the reported results).** Treat "Dr." and similar abbreviations as non-boundaries; give names stronger protection at sentence start; repair the phonetic key for transposed digraphs; add the contraction-without-apostrophe pairs (dont/don't) to the confusion sets. Any re-evaluation after these changes must use a fresh test set, because the current one now informs the design.
4. **Hindi** is only protected, not corrected; spelling correction inside Hindi would need its own lexicon and candidate generator.

## 9. Reproducing the results

```
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python setup_resources.py
python -m unittest discover -s tests
python cli.py tune
python cli.py eval-en --multilingual
python cli.py eval-hi
python app.py
```

## 10. Screenshots

All screenshots below were taken in the BITS Prayogshala virtual lab (Firefox, Python 3.13.9 in the project virtual environment) running the application at http://127.0.0.1:5000.

![Figure 1. Multi-sentence input "Teh quick brwon fox jumped over the lazy dgo. I went to there house." After "Check spelling", three words are highlighted (brwon → brown, dgo → do, there → their) and the original and corrected text are shown side by side.](screenshots/lab_01_input_and_highlights.png)

![Figure 2. A highlighted word selected: "brwon" is a non-word; "brown" is one transposition away, sounds alike and fits the context "quick … fox" (context probability 50%, score 0.73). The user can keep the original or accept the suggestion.](screenshots/lab_02_brwon_explanation.png)

![Figure 3. Failure case: "dgo" is corrected to "do" (score 0.61) instead of "dog" (0.58). Both are one edit away and the corpus has no "lazy do" or "lazy dog" bigram, so the frequency prior favours "do" (failure 2 in section 5). The original text and the other candidates stay available to the user. In the same sentence "Teh" is left unchanged (failure 1).](screenshots/lab_03_dgo_failure_case.png)

![Figure 4. The user overrides the suggestion by selecting the alternative candidate "dog"; the corrected text updates to "...the lazy dog. I went to their house."](screenshots/lab_04_dog_alternative_selected.png)

![Figure 5. Lab terminal: resources already present (Brown and words, 231,863-word vocabulary), all 18 unit tests pass, and the server starts. Each "Check spelling" logs an event=check line, and each "Apply & print to terminal" logs an event=apply line with the original and corrected text: first with "do" (19:11:31), then, after the user chose the alternative, with "dog" (19:12:07). The "Bad HTTP/0.9 request" errors at 19:08:22 are a TLS (https) handshake sent to the plain-HTTP development server, probably from opening https:// instead of http://; the app itself was unaffected.](screenshots/lab_05_terminal_tests_and_apply.png)

![Figure 6. Lab terminal (project virtual environment active): `python cli.py eval-en --multilingual` on the 44-sentence English test set. The figures are identical to those produced on the development machine and quoted in section 4: baseline F1 0.689, proposed F1 0.844, proposed with the multilingual enhancement F1 0.847.](screenshots/lab_06_eval_en.png)

![Figure 7. Lab terminal (Python 3.13.9, project virtual environment active): `python cli.py eval-hi` on the 27-sentence Hindi/Hinglish set. Without multilingual changes the false-correction rate is 0.184 (F1 0.071); with word-level language identification it is 0.006 (F1 0.800). The English regression check shows the cost: correction accuracy falls from 0.783 to 0.696. All values equal those on the development machine.](screenshots/lab_07_eval_hi.png)

![Figure 8. Minimising unnecessary corrections: in "Priya sent the adress of the NLP lab in Mumbai." only the misspelling "adress" is corrected to "address"; the name "Priya", the domain term "NLP" and the place name "Mumbai" are left untouched.](screenshots/lab_08_names_protected.png)

![Figure 9. Uncertain case: in "Tokenization and lemmatization are common preprocessing steps." the domain terms "Tokenization" and "lemmatization" are protected by the domain lexicon, while "preprocessing" is highlighted amber. The explanation reads: not in the dictionary and no close word was found; it may be a name, a term or another language; original kept. The only option offered is to keep the original, and the corrected text is unchanged. "preprocessing" is a valid word, so this also shows the vocabulary limitation discussed in section 5.](screenshots/lab_09_uncertain_word.png)

## 11. References and resources

- Bird, S., Klein, E., Loper, E. (2009). *Natural Language Processing with Python*. NLTK: https://www.nltk.org — Brown corpus and `words` list.
- Francis, W. N., Kučera, H. (1979). *Brown Corpus Manual*, Brown University.
- Norvig, P. *How to Write a Spelling Corrector*. https://norvig.com/spell-correct.html — baseline design.
- Damerau, F. J. (1964). A technique for computer detection and correction of spelling errors. *CACM* 7(3). Levenshtein, V. I. (1966). Binary codes capable of correcting deletions, insertions and reversals. *Soviet Physics Doklady* 10(8).
- Philips, L. (1990). Hanging on the Metaphone. *Computer Language* 7(12).
- Witten, I. H., Bell, T. C. (1991). The zero-frequency problem: estimating the probabilities of novel events in adaptive text compression. *IEEE Trans. Information Theory* 37(4).
- Kukich, K. (1992). Techniques for automatically correcting words in text. *ACM Computing Surveys* 24(4).
- Conneau, A. et al. (2020). Unsupervised cross-lingual representation learning at scale (XLM-R). *ACL 2020*.
- Flask 3.1 documentation: https://flask.palletsprojects.com
- **External data used:** the NLTK Brown corpus and the NLTK `words` list (word frequencies, bigram model, dictionary). The English and Hindi/Hinglish evaluation sentences, the domain lexicon, the Hinglish lexicon and the confusion sets were created for this project and are not taken from an external dataset.
- **Pretrained models:** none are used by the application. XLM-R is cited only in the design comparison (section 7.3) and was not run. **Libraries:** Flask and NLTK (see `requirements.txt`) and the Python standard library.
