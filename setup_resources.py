"""Download the NLTK corpora into ./nltk_data and build the lexicon cache.

Run once:  python setup_resources.py
Offline lab? Run it on a machine with internet, then copy the nltk_data/ folder
and data/cache/ into the same place in the project.
"""
from __future__ import annotations

import logging
import sys

from spellchecker.config import NLTK_DIR
from spellchecker.lexicon import Lexicon

log = logging.getLogger("setup_resources")


def _already_present(nltk, package: str) -> bool:
    try:
        nltk.data.find(f"corpora/{package}")
        return True
    except LookupError:
        return False


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    try:
        import nltk
    except ImportError:
        log.error("event=nltk_missing action='pip install -r requirements.txt'")
        return 1
    NLTK_DIR.mkdir(exist_ok=True)
    nltk.data.path.insert(0, str(NLTK_DIR))
    for package in ("brown", "words"):
        if _already_present(nltk, package):
            log.info("event=already_present package=%s", package)
            continue
        try:
            downloaded = nltk.download(package, download_dir=str(NLTK_DIR), quiet=True)
        except (OSError, ValueError) as exc:  # URLError is an OSError: no network / blocked host
            log.error("event=download_failed package=%s dir=%s error=%s", package, NLTK_DIR, exc)
            return 1
        if not downloaded:
            log.error("event=download_failed package=%s dir=%s", package, NLTK_DIR)
            return 1
        log.info("event=downloaded package=%s dir=%s", package, NLTK_DIR)
    lexicon = Lexicon.from_nltk(use_cache=False)
    log.info("event=lexicon_ready tokens=%d vocabulary=%d", lexicon.total, len(lexicon.known))
    return 0


if __name__ == "__main__":
    sys.exit(main())
