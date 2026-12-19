"""Grid-search the ranking parameters on the held-out dev set.

The dev set (data/english_dev.csv) is disjoint from the test set used for the
reported results, so tuning does not leak into the evaluation.
"""
from __future__ import annotations

import itertools
import logging
from dataclasses import replace
from typing import List, Tuple

from .config import Params
from .engine import SpellEngine
from .evaluation import Row, compute_metrics, run_system

log = logging.getLogger(__name__)

_STEP = 0.1
_THRESHOLDS = [0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75]
_MARGINS = [0.0, 0.03, 0.06, 0.10]
_REALWORD_MARGINS = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0]
# Wrongly changing a correct word is worse than missing a typo, so false
# corrections are penalised twice as heavily as missed corrections.
_FALSE_CORRECTION_PENALTY = 2.0
# With ~24 dev sentences a difference of one token is noise, so among near-ties we
# prefer the most conservative real-word margin (fewest changes to valid words).
_TIE_TOLERANCE = 0.02


def objective(engine: SpellEngine, rows: List[Row]) -> float:
    metrics = compute_metrics(run_system(engine, rows))
    accuracy = metrics["correction_accuracy"] or 0.0
    false_rate = metrics["false_correction_rate"] or 0.0
    return accuracy - _FALSE_CORRECTION_PENALTY * false_rate + 0.01 * (metrics["f1"] or 0.0)


def _weight_grid():
    steps = [round(i * _STEP, 2) for i in range(int(1 / _STEP) + 1)]
    for w_edit, w_phon, w_freq in itertools.product(steps, repeat=3):
        w_ctx = round(1.0 - w_edit - w_phon - w_freq, 2)
        if w_ctx >= 0:
            yield w_edit, w_phon, w_freq, w_ctx


def tune(engine: SpellEngine, dev_rows: List[Row]):
    """Return (best params, its dev objective, top-10 stage-1 table, (plateau size, grid size))."""
    scored: List[Tuple[float, Params]] = []
    candidates = [
        replace(engine.params, w_edit=we, w_phon=wp, w_freq=wf, w_ctx=wc, accept_threshold=t, margin=m)
        for (we, wp, wf, wc) in _weight_grid()
        for t in _THRESHOLDS
        for m in _MARGINS
    ]
    log.info("event=tuning_stage1 candidates=%d", len(candidates))
    for i, params in enumerate(candidates, 1):
        scored.append((objective(engine.with_params(params), dev_rows), params))
        if i % 1000 == 0:
            log.info("event=tuning_progress done=%d total=%d", i, len(candidates))
    # Ties are broken toward more context weight, the project's main hypothesis.
    scored.sort(key=lambda sp: (-sp[0], -sp[1].w_ctx))
    best_params = scored[0][1]

    stage2 = [(objective(engine.with_params(replace(best_params, realword_margin=rm)), dev_rows),
               replace(best_params, realword_margin=rm)) for rm in _REALWORD_MARGINS]
    top_score = max(score for score, _ in stage2)
    near_ties = [sp for sp in stage2 if sp[0] >= top_score - _TIE_TOLERANCE]
    chosen = max(near_ties, key=lambda sp: sp[1].realword_margin)
    return chosen[1], chosen[0], scored[:10], plateau_size(scored)


def plateau_size(scored: List[Tuple[float, Params]]) -> Tuple[int, int]:
    """(settings within the tie tolerance of the best, total settings) - shows how flat the optimum is."""
    best = scored[0][0]
    return sum(1 for score, _ in scored if score >= best - _TIE_TOLERANCE), len(scored)
