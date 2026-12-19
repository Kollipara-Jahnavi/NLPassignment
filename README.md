# Context-Aware Spell Checker — NLP Applications, Assignment 1 PS6 (Group 39)

Web-based spell checker (Flask + HTML/JS) that detects non-word and real-word errors,
generates candidates (edit distance + phonetics + dictionary), ranks them with a bigram
context model, explains each suggestion and keeps the original when evidence is weak.
Task B adds a lightweight Hindi/Hinglish enhancement (word-level language identification).

## Reproduce in the virtual lab

Developed and tested on Python 3.14 (Flask 3.1, NLTK 3.10). The web application was also run in the Prayogshala lab on Python 3.13.9. Do not upload or reuse a `.venv` created on another machine: create a fresh one in the lab with the commands below.

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python setup_resources.py          # downloads NLTK Brown + words into ./nltk_data, builds cache
python -m unittest discover -s tests -v
python cli.py tune                 # optional: grid-search parameters on data/english_dev.csv
python cli.py eval-en --multilingual   # Task A evaluation (+ baseline, ablations, regression)
python cli.py eval-hi              # Task B before/after evaluation
python experiments/langid_holdout.py   # hold-out check of the character language model
python build_submission.py         # assemble submission/Group39_NLP_A1_PS6.html (report + code + outputs)
python app.py                      # web app at http://127.0.0.1:5000
```

**If the corpus download is blocked** (it was on our network: `raw.githubusercontent.com` timed out), download `brown.zip` and `words.zip` from
`https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/corpora/` on any machine, unzip both into `nltk_data/corpora/`,
then run `python setup_resources.py` (it skips packages already present). If you cannot get Brown at all, `python -m pip install symspellpy`
makes the app fall back to that package's word-frequency lists; results will then differ from the reported ones. If the lab URL is not `127.0.0.1`, start with
`SPELL_HOST=0.0.0.0 SPELL_PORT=5000 python app.py`. Add `SPELL_MULTILINGUAL=1` for the Task B mode.

Quick terminal check: `python cli.py check "Teh quick brwon fox"`.

## Layout
| Path | Purpose |
|---|---|
| `app.py`, `templates/`, `static/` | Flask API and the HTML/JS front end |
| `spellchecker/` | Engine: `candidates`, `ranker`, `context`, `engine`, `baseline`, `multilingual`, `evaluation`, `tuning` |
| `data/` | Datasets (`english_eval.csv`, `english_dev.csv`, `hindi_eval.csv`), lexicons, confusion sets |
| `results/` | Generated metrics and failure-case CSVs |
| `product_testing/` | Template for the two-product comparison (filled in manually) |
| `tests/` | Unit tests (run without NLTK data) |

## API
- `POST /api/check` `{"text": "..."}` → issues with candidates, scores and explanations.
- `POST /api/apply` `{"text": "...", "decisions": [{"start":0,"end":5,"replacement":"..."}]}` → final text; prints original and corrected text on the server terminal.
- `GET /api/health`.

## Resources and references
- NLTK Brown corpus and `words` list (Francis & Kucera 1979; NLTK, Bird et al. 2009) — word frequencies, bigram model, dictionary.
- Norvig, "How to Write a Spelling Corrector" — edit-distance candidate generation (baseline design).
- Damerau (1964), Levenshtein (1966) — edit distance with transpositions.
- Philips (1990) Metaphone — basis for the simplified phonetic key.
- Witten & Bell (1991) — interpolation idea for the bigram model.


## GitHub Codespaces: NLTK resource configuration

NLTK may reject group-writable resource directories in
GitHub Codespaces. The application supports the optional
SPELL_NLTK_DIR environment variable to specify a private
resource directory.

Configure the resource location:

    mkdir -p "$HOME/.nlp_spellchecker/nltk_data"
    chmod 700 "$HOME/.nlp_spellchecker"
    chmod 700 "$HOME/.nlp_spellchecker/nltk_data"
    export SPELL_NLTK_DIR="$HOME/.nlp_spellchecker/nltk_data"

If the corpora are already available locally:

    cp -R nltk_data/corpora "$SPELL_NLTK_DIR/"
    chmod -R go-w "$SPELL_NLTK_DIR"

Configure resources and run tests:

    python setup_resources.py
    python -m unittest discover -s tests -v
    python cli.py eval-hi

Launch the multilingual application:

    SPELL_MULTILINGUAL=1 SPELL_HOST=0.0.0.0 python app.py

Open port 5000 through the Codespaces Ports panel.
