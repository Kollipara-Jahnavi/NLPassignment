"""Data classes returned by every checker (proposed engine and baseline)."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

# Token statuses
OK = "ok"  # valid word, nothing to report
PROTECTED = "protected"  # deliberately not checked (acronym, proper noun, other language, ...)
CORRECTED = "corrected"  # a correction was chosen automatically
UNCERTAIN = "uncertain"  # suspicious but evidence is insufficient: original kept, user decides

# Error kinds
NON_WORD = "non-word"
REAL_WORD = "real-word"


@dataclass
class CandidateInfo:
    word: str
    score: float
    distance: int
    operation: str
    phonetic_similarity: float = 0.0
    frequency: int = 0
    context_prob: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "word": self.word,
            "score": round(self.score, 3),
            "distance": self.distance,
            "operation": self.operation,
            "phonetic_similarity": round(self.phonetic_similarity, 2),
            "frequency": self.frequency,
            "context_prob": round(self.context_prob, 3),
        }


@dataclass
class TokenResult:
    start: int
    end: int
    original: str
    status: str = OK
    kind: Optional[str] = None
    suggestion: Optional[str] = None
    confidence: float = 0.0
    explanation: str = ""
    language: Optional[str] = None
    candidates: List[CandidateInfo] = field(default_factory=list)

    @property
    def flagged(self) -> bool:
        return self.status in (CORRECTED, UNCERTAIN)

    def output(self) -> str:
        """The word that appears in the automatically corrected text."""
        return self.suggestion if self.status == CORRECTED and self.suggestion else self.original

    def to_dict(self) -> Dict[str, Any]:
        return {
            "start": self.start,
            "end": self.end,
            "original": self.original,
            "status": self.status,
            "kind": self.kind,
            "suggestion": self.suggestion,
            "confidence": round(self.confidence, 3),
            "explanation": self.explanation,
            "language": self.language,
            "candidates": [c.to_dict() for c in self.candidates],
        }


@dataclass
class CheckResult:
    text: str
    tokens: List[TokenResult]

    @property
    def issues(self) -> List[TokenResult]:
        return [t for t in self.tokens if t.flagged]

    @property
    def corrected_text(self) -> str:
        return apply_replacements(self.text, [(t.start, t.end, t.output()) for t in self.tokens])

    def to_dict(self) -> Dict[str, Any]:
        return {
            "original": self.text,
            "corrected": self.corrected_text,
            "issues": [t.to_dict() for t in self.issues],
            "word_count": len(self.tokens),
        }


def apply_replacements(text: str, spans: List[tuple]) -> str:
    """Replace ``(start, end, new)`` spans; spans must not overlap."""
    pieces: List[str] = []
    cursor = 0
    for start, end, new in sorted(spans):
        pieces.append(text[cursor:start])
        pieces.append(new)
        cursor = end
    pieces.append(text[cursor:])
    return "".join(pieces)
