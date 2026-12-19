"""Flask backend for the context-aware spell checker.

Run:  python app.py        (then open http://127.0.0.1:5000)
Env:  SPELL_HOST, SPELL_PORT, SPELL_MULTILINGUAL=1 to enable the Task B enhancement.
"""
from __future__ import annotations

import json
import logging
import os
from typing import Any, Dict, List, Tuple

from flask import Flask, jsonify, render_template, request

from spellchecker.config import MAX_TEXT_CHARS
from spellchecker.factory import build_engine, build_lexicon
from spellchecker.results import apply_replacements
from spellchecker.tokenizer import match_case

log = logging.getLogger("app")

_MAX_REQUEST_BYTES = 64 * 1024
_MAX_DECISIONS = 1000
# The assignment requires original and corrected text on the terminal. The tool is
# single-user and local, nothing is persisted, and the text is truncated.
_TERMINAL_TEXT_LIMIT = 500


class BadRequest(ValueError):
    """Raised for malformed client input; the message is safe to return to the client."""


def _read_text(payload: Any) -> str:
    if not isinstance(payload, dict):
        raise BadRequest("Request body must be a JSON object.")
    text = payload.get("text")
    if not isinstance(text, str):
        raise BadRequest("Field 'text' must be a string.")
    if not text.strip():
        raise BadRequest("Field 'text' must not be empty.")
    if len(text) > MAX_TEXT_CHARS:
        raise BadRequest(f"Text is too long ({len(text)} characters; the limit is {MAX_TEXT_CHARS}).")
    return text


def _read_decisions(payload: Dict[str, Any]) -> List[Tuple[int, int, str]]:
    raw = payload.get("decisions", [])
    if not isinstance(raw, list) or len(raw) > _MAX_DECISIONS:
        raise BadRequest(f"Field 'decisions' must be a list of at most {_MAX_DECISIONS} items.")
    decisions = []
    for item in raw:
        if not (isinstance(item, dict) and isinstance(item.get("start"), int) and isinstance(item.get("end"), int)
                and isinstance(item.get("replacement"), str)):
            raise BadRequest("Each decision needs integer 'start', 'end' and a string 'replacement'.")
        decisions.append((item["start"], item["end"], item["replacement"]))
    return decisions


def _short(text: str) -> str:
    shortened = text if len(text) <= _TERMINAL_TEXT_LIMIT else text[:_TERMINAL_TEXT_LIMIT] + "…"
    return json.dumps(shortened, ensure_ascii=False)


def create_app(multilingual: bool = False) -> Flask:
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = _MAX_REQUEST_BYTES
    engine = build_engine(build_lexicon(), multilingual=multilingual)
    log.info("event=engine_ready multilingual=%s", multilingual)

    @app.get("/")
    def index():
        return render_template("index.html", max_chars=MAX_TEXT_CHARS)

    @app.get("/api/health")
    def health():
        return jsonify({"status": "ok", "multilingual": multilingual})

    @app.post("/api/check")
    def check():
        text = _read_text(request.get_json(silent=True))
        result = engine.check(text)
        log.info("event=check chars=%d issues=%d original=%s corrected=%s",
                 len(text), len(result.issues), _short(text), _short(result.corrected_text))
        return jsonify(result.to_dict())

    @app.post("/api/apply")
    def apply_decisions():
        """Build the final text from the user's accept/reject/alternative choices.

        The server re-checks the text and only honours replacements that are the
        original word or one of its own suggestions, so a client cannot inject
        arbitrary text through this endpoint.
        """
        payload = request.get_json(silent=True)
        text = _read_text(payload)
        decisions = _read_decisions(payload)
        issues = {(t.start, t.end): t for t in engine.check(text).issues}
        spans = []
        for start, end, replacement in decisions:
            issue = issues.get((start, end))
            if issue is None:
                raise BadRequest(f"No flagged word at position {start}-{end}.")
            allowed = {issue.original} | {match_case(issue.original, c.word) for c in issue.candidates}
            if issue.suggestion:
                allowed.add(issue.suggestion)
            if replacement not in allowed:
                raise BadRequest(f"'{replacement}' is not an offered correction for '{issue.original}'.")
            spans.append((start, end, replacement))
        corrected = apply_replacements(text, spans)
        log.info("event=apply decisions=%d original=%s corrected=%s", len(spans), _short(text), _short(corrected))
        return jsonify({"original": text, "corrected": corrected})

    @app.errorhandler(BadRequest)
    def handle_bad_request(error: BadRequest):
        return jsonify({"error": str(error)}), 400

    @app.errorhandler(413)
    def handle_too_large(_error):
        return jsonify({"error": "Request body is too large."}), 413

    @app.errorhandler(Exception)
    def handle_unexpected(error: Exception):
        if hasattr(error, "code") and isinstance(error.code, int):  # HTTP errors such as 404/405
            return jsonify({"error": getattr(error, "description", "Request failed.")}), error.code
        log.exception("event=unhandled_error error_type=%s", type(error).__name__)
        return jsonify({"error": "Internal error while checking the text."}), 500

    return app


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    app = create_app(multilingual=os.environ.get("SPELL_MULTILINGUAL") == "1")
    host = os.environ.get("SPELL_HOST", "127.0.0.1")
    try:
        port = int(os.environ.get("SPELL_PORT", "5000"))
    except ValueError as exc:
        raise SystemExit(f"SPELL_PORT must be an integer: {exc}") from exc
    app.run(host=host, port=port, debug=False)


if __name__ == "__main__":
    main()
