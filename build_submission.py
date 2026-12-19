"""Assemble the single-file HTML submission (report + code + datasets + outputs).

Run after the evaluations:
    python cli.py tune && python cli.py eval-en --multilingual && python cli.py eval-hi
    python experiments/langid_holdout.py
    python build_submission.py
Then open submission/Group39_NLP_A1_PS6.html in a browser and use Print -> Save as PDF if a PDF is needed.

Every number in the report text is read from results/*.json at build time so the
prose cannot drift from the data.
"""
from __future__ import annotations

import base64
import csv
import html
import json
import logging
import re
import sys
from collections import Counter
from datetime import date
from pathlib import Path
from typing import Callable, Dict, List

ROOT = Path(__file__).resolve().parent
OUT_PATH = ROOT / "submission" / "Group39_NLP_A1_PS6.html"
log = logging.getLogger("build_submission")

EN_ALIASES = {
    "base": "Baseline (dictionary + edit distance)",
    "noctx": "Proposed without context",
    "norw": "Proposed without real-word check",
    "full": "Proposed (full)",
    "ml": "Proposed + multilingual enhancement",
}
METRIC_ALIASES = {
    "P": "precision", "R": "recall", "F1": "f1", "CA": "correction_accuracy",
    "FCR": "false_correction_rate", "SA": "sentence_accuracy",
}
CODE_FILES = [
    "app.py", "cli.py", "setup_resources.py", "build_submission.py", "requirements.txt",
    "spellchecker/config.py", "spellchecker/tokenizer.py", "spellchecker/lexicon.py", "spellchecker/context.py",
    "spellchecker/candidates.py", "spellchecker/ranker.py", "spellchecker/explain.py", "spellchecker/results.py",
    "spellchecker/engine.py", "spellchecker/baseline.py", "spellchecker/multilingual.py",
    "spellchecker/evaluation.py", "spellchecker/tuning.py", "spellchecker/factory.py",
    "experiments/langid_holdout.py", "tests/test_core.py",
    "templates/index.html", "static/app.js", "static/style.css",
]
DATA_TEXT_FILES = ["data/confusion_sets.json", "data/domain_lexicon.txt", "data/extra_vocab.txt",
                   "data/hinglish_lexicon.txt", "data/tuned_params.json"]
DATASETS = ["data/english_eval.csv", "data/english_dev.csv", "data/hindi_eval.csv"]
FAILURE_CSVS = ["results/english_failures_proposed.csv", "results/english_failures_baseline.csv",
                "results/hindi_failures_before.csv", "results/hindi_failures_after.csv"]


class BuildError(RuntimeError):
    """A required input is missing or malformed; the message says how to produce it."""


# ---------------------------------------------------------------------------- inputs
def read_text(rel: str, hint: str = "") -> str:
    path = ROOT / rel
    try:
        return path.read_text(encoding="utf-8")
    except OSError as exc:
        extra = f" Produce it with: {hint}" if hint else ""
        raise BuildError(f"Cannot read {rel}: {exc}.{extra}") from exc


def read_json(rel: str, hint: str) -> dict:
    try:
        return json.loads(read_text(rel, hint))
    except json.JSONDecodeError as exc:
        raise BuildError(f"{rel} is not valid JSON: {exc}") from exc


def read_csv(rel: str, hint: str) -> List[Dict[str, str]]:
    path = ROOT / rel
    try:
        with open(path, encoding="utf-8", newline="") as fh:
            return list(csv.DictReader(fh))
    except OSError as exc:
        raise BuildError(f"Cannot read {rel}: {exc}. Produce it with: {hint}") from exc


# ---------------------------------------------------------------------- placeholders
def load_context() -> Dict[str, object]:
    en = read_json("results/english_results.json", "python cli.py eval-en --multilingual")["overall"]
    ml = read_json("results/multilingual_results.json", "python cli.py eval-hi")
    tune = read_json("results/tuning_summary.json", "python cli.py tune")
    hindi = {name[0]: metrics for name, metrics in ml["hindi"].items()}
    return {"en": en, "hi": hindi, "tune": tune}


def lexicon_tokens() -> str:
    try:
        sys.path.insert(0, str(ROOT))
        from spellchecker.factory import build_lexicon

        return f"{build_lexicon().total:,}"
    except (RuntimeError, ImportError, OSError) as exc:
        log.warning("event=lexicon_size_unavailable error=%s", exc)
        return "about 1.1 million"


def fmt(value) -> str:
    if value is None:
        return "n/a"
    return f"{value:.3f}" if isinstance(value, float) else str(value)


def make_resolver(ctx: Dict[str, object]) -> Callable[[str], str]:
    tokens_text = lexicon_tokens()

    def resolve(key: str) -> str:
        parts = key.split(":")
        kind = parts[0]
        try:
            if kind == "en":
                return fmt(ctx["en"][EN_ALIASES[parts[1]]][METRIC_ALIASES.get(parts[2], parts[2])])
            if kind == "hi":
                return fmt(ctx["hi"][parts[1]][METRIC_ALIASES.get(parts[2], parts[2])])
            if kind == "tune":
                return str(ctx["tune"][parts[1]])
            if kind == "count":
                rows = read_csv(f"results/{parts[1]}.csv", "python cli.py eval-hi")
                return str(Counter(r["likely_cause"] for r in rows)[parts[2]])
            if kind == "count_total":
                return str(len(read_csv(f"results/{parts[1]}.csv", "python cli.py eval-hi")))
            if kind == "lex" and parts[1] == "tokens":
                return tokens_text
            if kind == "include":
                text = read_text(parts[1], "see README")
                return re.sub(r"^(#{2,3}) ", lambda m: "#" * (len(m.group(1)) + 2) + " ", text, flags=re.M).strip()
        except (KeyError, IndexError) as exc:
            raise BuildError(f"Unknown placeholder {{{{{key}}}}} ({exc!r})") from exc
        raise BuildError(f"Unknown placeholder kind in {{{{{key}}}}}")

    return resolve


# --------------------------------------------------------------- tiny markdown -> html
_RAW: List[str] = []


def _inline(text: str) -> str:
    codes: List[str] = []

    def stash(match: "re.Match[str]") -> str:
        codes.append(f"<code>{html.escape(match.group(1))}</code>")
        return f"\x00{len(codes) - 1}\x00"

    text = re.sub(r"`([^`]+)`", stash, text)
    text = html.escape(text, quote=False)
    text = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", text)
    text = re.sub(r"(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])", r"<em>\1</em>", text)
    text = re.sub(r"(?<![\w])_(?!\s)(.+?)(?<!\s)_(?![\w])", r"<em>\1</em>", text)
    text = re.sub(r"\[([^\]]+)\]\((https?://[^)\s]+)\)", r'<a href="\2">\1</a>', text)
    text = re.sub(r"(?<![\"'>])(https?://[^\s<)]+)", r'<a href="\1">\1</a>', text)
    return re.sub(r"\x00(\d+)\x00", lambda m: codes[int(m.group(1))], text)


def _table(lines: List[str]) -> str:
    def cells(line: str) -> List[str]:
        return [c.strip() for c in line.strip().strip("|").split("|")]

    header, body = cells(lines[0]), [cells(l) for l in lines[2:]]
    out = ["<table><thead><tr>" + "".join(f"<th>{_inline(c)}</th>" for c in header) + "</tr></thead><tbody>"]
    for row in body:
        out.append("<tr>" + "".join(f"<td>{_inline(c)}</td>" for c in row) + "</tr>")
    out.append("</tbody></table>")
    return "".join(out)


def _figure(line: str) -> str:
    """Render `![caption](screenshots/name.png)` as an inline base64 image.

    The submission must be one self-contained file, so images are embedded rather
    than linked. Only PNGs inside report/screenshots/ are accepted.
    """
    match = re.fullmatch(r"!\[([^\]]*)\]\(([^)\s]+)\)\s*", line)
    if not match:
        raise BuildError(f"Malformed image line in report: {line!r}. Use ![caption](screenshots/name.png)")
    caption, rel = match.groups()
    shots_dir = (ROOT / "report" / "screenshots").resolve()
    path = (ROOT / "report" / rel).resolve()
    if not path.is_relative_to(shots_dir) or path.suffix.lower() != ".png":
        raise BuildError(f"Image {rel!r} must be a .png inside report/screenshots/")
    try:
        data = base64.b64encode(path.read_bytes()).decode("ascii")
    except OSError as exc:
        raise BuildError(f"Cannot read screenshot {rel}: {exc}") from exc
    alt = html.escape(caption, quote=True)
    return f'<figure><img src="data:image/png;base64,{data}" alt="{alt}"><figcaption>{_inline(caption)}</figcaption></figure>'


def markdown_to_html(md: str) -> str:
    lines, out, i = md.splitlines(), [], 0
    while i < len(lines):
        line = lines[i]
        if line.startswith("!["):
            out.append(_figure(line))
            i += 1
        elif line.startswith("```"):
            i += 1
            block = []
            while i < len(lines) and not lines[i].startswith("```"):
                block.append(lines[i])
                i += 1
            out.append(f"<pre>{html.escape(chr(10).join(block))}</pre>")
            i += 1
        elif line.startswith("@@RAW"):
            out.append(_RAW[int(line[5:-2])])
            i += 1
        elif re.match(r"^#{1,6} ", line):
            level = len(line) - len(line.lstrip("#"))
            out.append(f"<h{level}>{_inline(line[level + 1:])}</h{level}>")
            i += 1
        elif line.startswith("|") and i + 1 < len(lines) and re.match(r"^\|[\s:|-]+\|?\s*$", lines[i + 1]):
            block = []
            while i < len(lines) and lines[i].startswith("|"):
                block.append(lines[i])
                i += 1
            out.append(_table(block))
        elif re.match(r"^(- |\d+\. )", line):
            ordered = line[0].isdigit()
            items = []
            while i < len(lines) and re.match(r"^(\s*)(- |\d+\. )", lines[i]):
                indent = len(lines[i]) - len(lines[i].lstrip())
                items.append((indent, re.sub(r"^\s*(- |\d+\. )", "", lines[i])))
                i += 1
            tag = "ol" if ordered else "ul"
            out.append(f"<{tag}>" + "".join(f'<li style="margin-left:{ind * 8}px">{_inline(t)}</li>' for ind, t in items) + f"</{tag}>")
        elif not line.strip():
            i += 1
        else:
            para = [line]
            i += 1
            while i < len(lines) and lines[i].strip() and not re.match(r"^(#{1,6} |\||```|- |\d+\. |@@RAW)", lines[i]):
                para.append(lines[i])
                i += 1
            out.append(f"<p>{_inline(' '.join(para))}</p>")
    return "\n".join(out)


def render_report(resolve: Callable[[str], str]) -> str:
    md = read_text("report/report.md")

    def svg(match: "re.Match[str]") -> str:
        _RAW.append(read_text(match.group(1)))
        return f"@@RAW{len(_RAW) - 1}@@"

    md = re.sub(r"^\{\{svg:([^}]+)\}\}$", svg, md, flags=re.M)
    md = re.sub(r"\{\{([^}]+)\}\}", lambda m: resolve(m.group(1).strip()), md)
    return markdown_to_html(md)


# ------------------------------------------------------------------------- appendices
def csv_table(rel: str, hint: str) -> str:
    rows = read_csv(rel, hint)
    if not rows:
        return "<p><em>No rows.</em></p>"
    head = "".join(f"<th>{html.escape(k)}</th>" for k in rows[0])
    body = "".join("<tr>" + "".join(f"<td>{html.escape(v)}</td>" for v in r.values()) + "</tr>" for r in rows)
    return f"<table class='small'><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>"


def appendices() -> str:
    parts = ["<h1 id='appendix'>Appendices</h1>", "<h2>A. How to run (README)</h2>",
             markdown_to_html(read_text("README.md")), "<h2>B. Contributions</h2>",
             markdown_to_html(read_text("CONTRIBUTIONS.md")), "<h2>C. Datasets</h2>"]
    for rel in DATASETS:
        parts += [f"<h3>{rel}</h3>", csv_table(rel, "see data/")]
    parts.append("<h2>D. Failure cases (automatic cause column is a first guess)</h2>")
    for rel in FAILURE_CSVS:
        parts += [f"<h3>{rel}</h3>", csv_table(rel, "python cli.py eval-en / eval-hi")]
    parts.append("<h2>E. Lexicons and parameters</h2>")
    for rel in DATA_TEXT_FILES:
        parts += [f"<h3>{rel}</h3>", f"<pre>{html.escape(read_text(rel, 'python cli.py tune'))}</pre>"]
    parts.append("<h2>F. Source code</h2>")
    for rel in CODE_FILES:
        parts += [f"<h3>{rel}</h3>", f"<pre>{html.escape(read_text(rel))}</pre>"]
    return "\n".join(parts)


CSS = """
body{font:15px/1.55 system-ui,-apple-system,'Segoe UI',sans-serif;color:#1a1f36;max-width:1000px;margin:2rem auto;padding:0 1rem}
h1{font-size:1.6rem;border-bottom:2px solid #1434cb;padding-bottom:.2rem} h2{font-size:1.3rem;margin-top:2rem}
h3{font-size:1.1rem} table{border-collapse:collapse;margin:.8rem 0;width:100%} th,td{border:1px solid #c9cfdd;padding:.3rem .5rem;text-align:left;vertical-align:top}
th{background:#eef1fb} table.small{font-size:.78rem} pre{background:#f6f7fb;border:1px solid #c9cfdd;padding:.6rem;overflow:auto;font-size:.78rem;white-space:pre-wrap}
code{background:#f1f3fa;padding:0 .2rem;border-radius:3px} svg{max-width:100%;height:auto;border:1px solid #c9cfdd;border-radius:6px;margin:.5rem 0}
figure{margin:1rem 0} figure img{max-width:100%;height:auto;border:1px solid #c9cfdd;border-radius:6px} figcaption{font-size:.85rem;color:#444}
@media print{body{max-width:none;margin:0} h1{page-break-before:always} pre{page-break-inside:auto} figure{page-break-inside:avoid}}
"""


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    try:
        resolve = make_resolver(load_context())
        body = render_report(resolve) + "\n" + appendices()
    except BuildError as exc:
        log.error("event=build_failed error=%s", exc)
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    page = (f"<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'><title>NLP A1 PS6 - Group 39</title>"
            f"<style>{CSS}</style></head><body>{body}<p><em>Generated {date.today().isoformat()} by build_submission.py</em></p></body></html>")
    OUT_PATH.parent.mkdir(exist_ok=True)
    OUT_PATH.write_text(page, encoding="utf-8")
    log.info("event=submission_built path=%s bytes=%d", OUT_PATH, len(page.encode("utf-8")))
    return 0


if __name__ == "__main__":
    sys.exit(main())
