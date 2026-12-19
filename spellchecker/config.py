"""Paths and tunable parameters shared by the engine, the tuner and the web app."""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
NLTK_DIR = Path(os.environ.get("SPELL_NLTK_DIR", str(ROOT / "nltk_data"))).expanduser().resolve()
CACHE_PATH = DATA_DIR / "cache" / "lexicon_cache.json.gz"
TUNED_PARAMS_PATH = DATA_DIR / "tuned_params.json"
RESULTS_DIR = ROOT / "results"

# Upper bound on text accepted by the engine and the API; keeps candidate
# generation (the expensive step) bounded for any single request.
MAX_TEXT_CHARS = 5000


@dataclass(frozen=True)
class Params:
    """Ranking and decision parameters.

    The four ``w_*`` weights are tuned on the held-out dev set (``cli.py tune``)
    and must sum to 1 so that the final score stays in [0, 1] and the
    ``accept_threshold`` keeps a stable meaning.
    """

    w_edit: float = 0.30  # lexical similarity (Damerau-Levenshtein)
    w_phon: float = 0.15  # phonetic similarity (Metaphone-style key)
    w_freq: float = 0.15  # corpus frequency prior
    w_ctx: float = 0.40  # bigram context probability
    accept_threshold: float = 0.60  # minimum score to auto-correct a non-word
    margin: float = 0.05  # minimum lead over the runner-up candidate
    realword_margin: float = 4.0  # log-likelihood gain needed to replace a valid word
    max_auto_distance: int = 2  # never auto-correct beyond this edit distance
    ctx_temperature: float = 1.0  # softens the context softmax
    langid_margin: float = 0.15  # per-bigram log-ratio needed to trust char-level language ID

    def __post_init__(self) -> None:
        weights = (self.w_edit, self.w_phon, self.w_freq, self.w_ctx)
        if any(w < 0 for w in weights):
            raise ValueError(f"Params weights must be non-negative, got {weights}")
        if abs(sum(weights) - 1.0) > 1e-6:
            raise ValueError(f"Params weights must sum to 1, got {sum(weights):.4f}")
        if self.ctx_temperature <= 0:
            raise ValueError("ctx_temperature must be positive")


def load_params(path: Path = TUNED_PARAMS_PATH) -> Params:
    """Return tuned parameters if ``tune`` has been run, otherwise the defaults."""
    if not path.exists():
        return Params()
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Cannot read tuned parameters from {path}: {exc}") from exc
    allowed = {f.name for f in fields(Params)}
    unknown = set(raw) - allowed
    if unknown:
        raise ValueError(f"Unknown parameter(s) {sorted(unknown)} in {path}")
    return replace(Params(), **raw)


def save_params(params: Params, path: Path = TUNED_PARAMS_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(asdict(params), indent=2) + "\n", encoding="utf-8")
