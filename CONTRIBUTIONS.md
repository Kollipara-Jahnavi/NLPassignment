# Contributions — Group 39

## Members
| Name | BITS ID | Institute e-mail |
|---|---|---|
| Jayant Kumar Samal | 2025aa05850 | 2025aa05850@wilp.bits-pilani.ac.in |
| Jandyala Sasanka | 2025aa05970 | 2025aa05970@wilp.bits-pilani.ac.in |
| Jahnavi Kollipara | 2025ab05120 | 2025ab05120@wilp.bits-pilani.ac.in |
| Chaitra P | 2025ab05200 | 2025ab05200@wilp.bits-pilani.ac.in |

## Contribution summary
| Member | What they did |
|---|---|
| Jayant Kumar Samal | _group to confirm_ |
| Jandyala Sasanka | _group to confirm_ |
| Jahnavi Kollipara | Conducted independent LanguageTool testing on eight multilingual sentences; documented experimental observations and screenshots; reproduced all 18 unit tests and the 27-sentence multilingual evaluation in GitHub Codespaces; evaluated the proposed application on the same eight-sentence subset; analyzed mixed-script processing and false corrections; resolved NLTK resource permission issues through configurable resource directories; improved reproducibility and technical documentation; implemented a reproducible Hindi failure-cause audit, distinguished broken Devanagari fragments from intact Hindi tokens, and verified the remaining multilingual language-identification failures. |
| Chaitra P | Built the initial implementation of the spell checker, the evaluation code and the datasets (with the AI coding assistant, see "AI assistance" below). Set up the project in the Prayogshala virtual lab (fresh virtual environment, dependencies, resources) and ran the web application, the 18 unit tests, `eval-en` and `eval-hi` there. Took the lab screenshots in the report. Carried out the Microsoft Word part of the product comparison |

## Ownership
The split below is a proposal. The group must write each member's name against the
module they actually worked on, and each member commits their own modules under their own
git identity (`git config user.name` / `user.email`). Run `git shortlog -sn --all` and
`git log --stat --author="<name>"` to show the split from history. Record only work that
was actually done, and update this table if the split changes.

| Slot | Owner (group to confirm) | Primary ownership | Files | Report sections |
|---|---|---|---|---|
| 1 | _group to confirm_ | Web interface and Flask backend; virtual-lab setup; screenshots | `app.py`, `templates/`, `static/`, `README.md`, `requirements.txt` | A.1, A.2, screenshots |
| 2 | _group to confirm_ | Spell-checking engine: candidate generation, ranking, decision logic, parameter tuning | `spellchecker/candidates.py`, `ranker.py`, `engine.py`, `context.py`, `tuning.py` | A.3, parameter justification |
| 3 | _group to confirm_ | English datasets, baseline, metrics, failure analysis | `data/english_*.csv`, `spellchecker/baseline.py`, `evaluation.py`, `cli.py eval-en` | A.4, failure cases |
| 4 | _group to confirm_ | Task B: Hindi dataset, language ID enhancement, product testing, architecture diagram | `data/hindi_eval.csv`, `data/hinglish_lexicon.txt`, `spellchecker/multilingual.py`, `product_testing/` | B.1, B.2 |

## Shared work
- Technical report: each member writes and signs the sections listed above; Member 1 merges.
- Cross-review: every module gets a review from a different member before submission (note reviewer here).

| Module | Author | Reviewer |
|---|---|---|
| web app | | |
| engine | | |
| evaluation | | |
| multilingual | | |

## AI assistance
Starter code was drafted with an AI assistant (Claude Code). Each member must read, run and
be able to explain their modules. Declare AI use in the report if the course policy requires it.
