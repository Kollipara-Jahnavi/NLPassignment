"""Metrics, failure analysis and report tables.

Metric definitions (token level; a token is a word produced by the tokenizer):
  gold error   : token whose input form differs from the expected form
  flagged      : the checker corrected the token or marked it "uncertain"
  detection    : precision = TP/(TP+FP), recall = TP/(TP+FN), F1 = 2PR/(P+R)
                 TP = flagged gold error, FP = flagged non-error, FN = unflagged gold error
  correction accuracy     : gold errors whose final output equals the expected word / gold errors
  false correction rate   : non-error tokens whose output was changed / non-error tokens
"""
from __future__ import annotations

import csv
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

from .lexicon import Lexicon
from .results import CORRECTED, PROTECTED, REAL_WORD, UNCERTAIN
from .tokenizer import has_devanagari, normalise, tokenize


@dataclass
class Row:
    id: str
    category: str
    input: str
    expected: str
    notes: str = ""


@dataclass
class Outcome:
    row_id: str
    category: str
    position: int
    original: str
    expected: str
    output: str
    status: str
    kind: Optional[str]
    language: Optional[str]
    candidate_words: List[str]
    sentence: str

    @property
    def is_error(self) -> bool:
        return self.original != self.expected

    @property
    def flagged(self) -> bool:
        return self.status in (CORRECTED, UNCERTAIN)

    @property
    def changed(self) -> bool:
        return self.output != self.original

    @property
    def correct(self) -> bool:
        return self.output == self.expected


def load_rows(path: Path) -> List[Row]:
    try:
        with open(path, encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            rows = [Row(r["id"], r["category"], r["input"], r["expected"], r.get("notes", "")) for r in reader]
    except (OSError, KeyError) as exc:
        raise ValueError(f"Cannot load dataset {path}: {exc!r}") from exc
    if not rows:
        raise ValueError(f"Dataset {path} has no rows")
    return rows


def validate_rows(rows: Iterable[Row], unicode_aware: bool) -> None:
    """Fail early if input/expected cannot be aligned token by token."""
    for row in rows:
        n_in = len(tokenize(row.input, unicode_aware))
        n_exp = len(tokenize(row.expected, unicode_aware))
        if n_in != n_exp:
            raise ValueError(f"Row {row.id}: input has {n_in} words but expected has {n_exp}; keep word counts equal")


def run_system(system, rows: Iterable[Row]) -> List[Outcome]:
    outcomes: List[Outcome] = []
    for row in rows:
        unicode_aware = getattr(system, "unicode_aware", False)
        expected_tokens = tokenize(row.expected, unicode_aware)
        result = system.check(row.input)
        if len(result.tokens) != len(expected_tokens):
            raise ValueError(f"Row {row.id}: tokenisation mismatch ({len(result.tokens)} vs {len(expected_tokens)})")
        for pos, (token, expected) in enumerate(zip(result.tokens, expected_tokens)):
            outcomes.append(
                Outcome(
                    row.id, row.category, pos, token.original, expected.text, token.output(),
                    token.status, token.kind, token.language, [c.word for c in token.candidates], row.input,
                )
            )
    return outcomes


def _ratio(num: int, den: int) -> Optional[float]:
    return num / den if den else None


def compute_metrics(outcomes: List[Outcome]) -> Dict[str, Any]:
    tp = sum(o.is_error and o.flagged for o in outcomes)
    fp = sum(not o.is_error and o.flagged for o in outcomes)
    fn = sum(o.is_error and not o.flagged for o in outcomes)
    errors = [o for o in outcomes if o.is_error]
    clean = [o for o in outcomes if not o.is_error]
    precision = _ratio(tp, tp + fp)
    recall = _ratio(tp, tp + fn)
    f1 = None if not precision or not recall else 2 * precision * recall / (precision + recall)
    by_sentence: Dict[str, bool] = defaultdict(lambda: True)
    for o in outcomes:
        by_sentence[o.row_id] &= o.correct
    return {
        "tokens": len(outcomes),
        "gold_errors": len(errors),
        "tp": tp, "fp": fp, "fn": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "correction_accuracy": _ratio(sum(o.correct for o in errors), len(errors)),
        "false_correction_rate": _ratio(sum(o.changed for o in clean), len(clean)),
        "sentence_accuracy": _ratio(sum(by_sentence.values()), len(by_sentence)),
    }


def metrics_by_category(outcomes: List[Outcome]) -> Dict[str, Dict[str, Any]]:
    groups: Dict[str, List[Outcome]] = defaultdict(list)
    for o in outcomes:
        groups[o.category].append(o)
    return {cat: compute_metrics(items) for cat, items in sorted(groups.items())}


def _fmt(value: Optional[float]) -> str:
    return "n/a" if value is None else f"{value:.3f}"


def metrics_table(named: Dict[str, Dict[str, Any]]) -> str:
    """Markdown table: one row per system (or category)."""
    header = "| System | Gold errors | P | R | F1 | Correction acc. | False-correction rate | Sentence acc. |"
    lines = [header, "|---|---|---|---|---|---|---|---|"]
    for name, m in named.items():
        lines.append(
            f"| {name} | {m['gold_errors']} | {_fmt(m['precision'])} | {_fmt(m['recall'])} | {_fmt(m['f1'])} | "
            f"{_fmt(m['correction_accuracy'])} | {_fmt(m['false_correction_rate'])} | {_fmt(m['sentence_accuracy'])} |"
        )
    return "\n".join(lines)


def failure_type(o: Outcome) -> Optional[str]:
    if o.is_error and not o.flagged:
        return "missed error"
    if o.is_error and o.changed and not o.correct:
        return "wrong correction"
    if o.is_error and not o.changed:
        return "flagged, left uncorrected"
    if not o.is_error and o.changed:
        return "false correction"
    if not o.is_error and o.flagged:
        return "false flag (original kept)"
    return None


def likely_cause(o: Outcome, lexicon: Lexicon, hinglish: Iterable[str], unicode_aware: bool) -> str:
    """Heuristic first guess at the root cause; the group should confirm each one by hand.

    Rules, in order: fragments of non-Latin words -> tokenization; Romanized Hindi
    words changed or flagged -> vocabulary/language identification; valid words changed
    by the context check -> contextual representation; otherwise decided by whether the
    expected word was among the candidates (ranking) or not (candidate generation).
    """
    word = normalise(o.original)
    sentence_has_deva = has_devanagari(o.sentence)
    if not unicode_aware and sentence_has_deva and (has_devanagari(o.original) or len(word) <= 2) and o.flagged:
        return "tokenization"
    if word in set(hinglish) and (o.changed or o.flagged):
        return "language identification" if lexicon.is_known(word) else "vocabulary limitation"
    if o.kind == REAL_WORD:
        return "contextual representation"
    if o.status == PROTECTED:
        return "vocabulary limitation"
    if o.is_error and o.changed:
        return "candidate ranking" if o.expected.lower() in {c.lower() for c in o.candidate_words} else "candidate generation"
    if o.is_error and not o.flagged:
        return "contextual representation" if lexicon.is_known(word) else "vocabulary limitation"
    if not o.is_error and o.flagged and not lexicon.is_known(word):
        return "vocabulary limitation"
    return "candidate generation"


def failures(
    outcomes: List[Outcome], lexicon: Lexicon, hinglish: Iterable[str] = (), unicode_aware: bool = False
) -> List[Dict[str, str]]:
    hinglish = list(hinglish)
    rows = []
    for o in outcomes:
        kind = failure_type(o)
        if kind is None:
            continue
        rows.append(
            {
                "row_id": o.row_id, "category": o.category, "sentence": o.sentence, "token": o.original,
                "expected": o.expected, "output": o.output, "failure_type": kind,
                "likely_cause": likely_cause(o, lexicon, hinglish, unicode_aware), "manual_notes": "",
            }
        )
    return rows


def write_csv(path: Path, rows: List[Dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0]) if rows else ["row_id", "category", "sentence", "token", "expected", "output",
                                         "failure_type", "likely_cause", "manual_notes"]
    with open(path, "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
