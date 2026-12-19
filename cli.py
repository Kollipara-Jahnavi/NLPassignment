"""Command-line entry point.

  python cli.py check "Teh quick brwon fox"     # check text, print original/corrected
  python cli.py check                           # interactive prompt
  python cli.py tune                            # grid-search parameters on the dev set
  python cli.py eval-en [--multilingual]        # Task A evaluation (+ baseline, ablations)
  python cli.py eval-hi                         # Task B evaluation (before / after enhancement)
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import replace
from typing import Dict

from spellchecker.config import DATA_DIR, RESULTS_DIR, Params, load_params, save_params
from spellchecker.engine import SpellEngine, ablation_params
from spellchecker.evaluation import (
    compute_metrics, failures, load_rows, metrics_by_category, metrics_table, run_system, validate_rows, write_csv,
)
from spellchecker.factory import build_baseline, build_engine, build_lexicon, hinglish_words
from spellchecker.tuning import tune

log = logging.getLogger("cli")


def _print_check(engine, text: str) -> None:
    result = engine.check(text)
    print(f"Original : {result.text}")
    print(f"Corrected: {result.corrected_text}")
    for issue in result.issues:
        suggestion = issue.suggestion or "(kept)"
        print(f"  [{issue.status}/{issue.kind}] {issue.original} -> {suggestion}\n      {issue.explanation}")


def cmd_check(args) -> int:
    engine = build_engine(build_lexicon(), multilingual=args.multilingual)
    if args.text:
        _print_check(engine, " ".join(args.text))
        return 0
    print("Enter text (empty line to quit):")
    while True:
        try:
            line = input("> ").strip()
        except EOFError:  # piped input or Ctrl-D ends the session cleanly
            return 0
        if not line:
            return 0
        _print_check(engine, line)


def cmd_tune(_args) -> int:
    lexicon = build_lexicon()
    engine = build_engine(lexicon, params=Params())
    dev = load_rows(DATA_DIR / "english_dev.csv")
    validate_rows(dev, unicode_aware=False)
    best, score, top, (plateau, grid) = tune(engine, dev)
    save_params(best)
    default_metrics = compute_metrics(run_system(engine, dev))
    tuned_metrics = compute_metrics(run_system(engine.with_params(best), dev))
    lines = [
        "## Parameter tuning (dev set: data/english_dev.csv, %d sentences)" % len(dev),
        f"Selected: {best}",
        f"Dev objective: {score:.3f}. {plateau} of {grid} grid settings are within the tie tolerance of the best, "
        "so the optimum is flat and the dev set is small; treat the exact values as indicative.",
        "", metrics_table({"Default parameters": default_metrics, "Tuned parameters": tuned_metrics}),
        "", "Top-10 stage-1 settings (objective, weights, threshold, margin):",
    ]
    lines += [f"- {v:.3f}  edit={p.w_edit} phon={p.w_phon} freq={p.w_freq} ctx={p.w_ctx} "
              f"thr={p.accept_threshold} margin={p.margin}" for v, p in top]
    _write_outputs("tuning_summary", {"selected": best.__dict__, "dev_objective": score,
                                      "plateau": plateau, "grid": grid}, "\n".join(lines))
    return 0


def _write_outputs(name: str, payload: dict, markdown: str) -> None:
    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / f"{name}.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    (RESULTS_DIR / f"{name}.md").write_text(markdown + "\n", encoding="utf-8")
    print(markdown)
    print(f"\nSaved results/{name}.json and results/{name}.md")


def cmd_eval_en(args) -> int:
    lexicon = build_lexicon()
    params = load_params()
    rows = load_rows(DATA_DIR / "english_eval.csv")
    validate_rows(rows, unicode_aware=False)
    proposed = build_engine(lexicon, params)
    systems = {
        "Baseline (dictionary + edit distance)": build_baseline(lexicon),
        "Proposed without context": proposed.with_params(ablation_params(params, no_context=True)),
        "Proposed without real-word check": proposed.with_params(replace(params, realword_margin=1e9)),
        "Proposed (full)": proposed,
    }
    if args.multilingual:
        systems["Proposed + multilingual enhancement"] = build_engine(lexicon, params, multilingual=True)
    outcomes = {name: run_system(system, rows) for name, system in systems.items()}
    overall = {name: compute_metrics(o) for name, o in outcomes.items()}
    sections = [f"## English test set ({len(rows)} sentences) — overall", metrics_table(overall)]
    per_category: Dict[str, dict] = {}
    for name in ("Baseline (dictionary + edit distance)", "Proposed (full)"):
        per_category[name] = metrics_by_category(outcomes[name])
        sections += [f"\n### {name} — by category", metrics_table(per_category[name])]
    sections.append(f"\nParameters: {params}")
    for name in ("Baseline (dictionary + edit distance)", "Proposed (full)"):
        slug = "baseline" if name.startswith("Baseline") else "proposed"
        write_csv(RESULTS_DIR / f"english_failures_{slug}.csv", failures(outcomes[name], lexicon))
    _write_outputs("english_results", {"overall": overall, "by_category": per_category}, "\n".join(sections))
    return 0


def cmd_eval_hi(_args) -> int:
    lexicon = build_lexicon()
    params = load_params()
    hindi = load_rows(DATA_DIR / "hindi_eval.csv")
    english = load_rows(DATA_DIR / "english_eval.csv")
    validate_rows(hindi, unicode_aware=True)
    validate_rows(hindi, unicode_aware=False)
    stage_a = build_engine(lexicon, params)
    stage_c = build_engine(lexicon, params, multilingual=True)
    stage_b = SpellEngine(lexicon, params, unicode_aware=True)  # tokenizer fix only
    systems = {
        "A. Task A application (no multilingual changes)": stage_a,
        "B. + Unicode-aware tokenizer": stage_b,
        "C. + word-level language identification": stage_c,
    }
    hindi_out = {name: run_system(s, hindi) for name, s in systems.items()}
    english_out = {name: run_system(s, english) for name, s in systems.items() if name[0] in "AC"}
    hindi_metrics = {name: compute_metrics(o) for name, o in hindi_out.items()}
    english_metrics = {name: compute_metrics(o) for name, o in english_out.items()}
    first, last = list(systems)[0], list(systems)[-1]
    sections = [
        f"## Hindi/Hinglish set ({len(hindi)} sentences) — before vs after", metrics_table(hindi_metrics),
        f"\n### {first} — by category", metrics_table(metrics_by_category(hindi_out[first])),
        f"\n### {last} — by category", metrics_table(metrics_by_category(hindi_out[last])),
        "\n## English regression check (same English test set as Task A)", metrics_table(english_metrics),
    ]
    hinglish = hinglish_words()
    write_csv(RESULTS_DIR / "hindi_failures_before.csv", failures(hindi_out[first], lexicon, hinglish, False))
    write_csv(RESULTS_DIR / "hindi_failures_after.csv", failures(hindi_out[last], lexicon, hinglish, True))
    payload = {"hindi": hindi_metrics, "english_regression": english_metrics}
    _write_outputs("multilingual_results", payload, "\n".join(sections))
    return 0


def main(argv=None) -> int:
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p_check = sub.add_parser("check")
    p_check.add_argument("text", nargs="*")
    p_check.add_argument("--multilingual", action="store_true")
    p_check.set_defaults(func=cmd_check)
    sub.add_parser("tune").set_defaults(func=cmd_tune)
    p_en = sub.add_parser("eval-en")
    p_en.add_argument("--multilingual", action="store_true")
    p_en.set_defaults(func=cmd_eval_en)
    sub.add_parser("eval-hi").set_defaults(func=cmd_eval_hi)
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except (RuntimeError, ValueError, FileNotFoundError) as exc:
        log.error("event=command_failed command=%s error=%s", args.command, exc)
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
