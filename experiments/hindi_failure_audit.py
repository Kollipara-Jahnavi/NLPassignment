from pathlib import Path
from collections import Counter
from spellchecker.factory import build_lexicon, build_engine
from spellchecker.evaluation import load_rows, run_system, failure_type
from spellchecker.tokenizer import tokenize, has_devanagari

lexicon = build_lexicon()
original = build_engine(lexicon)
enhanced = build_engine(lexicon, multilingual=True)

rows = load_rows(Path("data/hindi_eval.csv"))
counts = Counter()

for row in rows:
    whole = {
        (t.start, t.end)
        for t in tokenize(row.input, True)
    }

    for token in original.check(row.input).tokens:
        if token.flagged and has_devanagari(token.original):
            if (token.start, token.end) in whole:
                counts["Intact Hindi words"] += 1
            else:
                counts["Broken word fragments"] += 1

print("Refined Devanagari failure analysis:")
for cause, count in counts.items():
    print(cause, ":", count)

print("\nRemaining failures after enhancement:")

for outcome in run_system(enhanced, rows):
    failure = failure_type(outcome)

    if failure:
        print(
            outcome.row_id,
            outcome.original,
            "->",
            outcome.output,
            "| Language:", outcome.language,
            "| Failure:", failure
        )
