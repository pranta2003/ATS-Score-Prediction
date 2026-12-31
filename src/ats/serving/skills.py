"""Serving-only skills vocabulary matcher (keeps src/ats/rubric.py unchanged)."""

from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
SKILLS_VOCAB_PATH = PROJECT_ROOT / "data" / "skills_vocab.txt"

SKILL_ALIASES: dict[str, str] = {
    "js": "javascript",
    "ts": "typescript",
    "ml": "machine learning",
    "dl": "deep learning",
    "nlp": "natural language processing",
    "k8s": "kubernetes",
    "postgres": "postgresql",
    "sklearn": "scikit-learn",
    "tf": "tensorflow",
    "gcp": "google cloud",
    "pos": "point of sale",
    "cicd": "ci/cd",
    "ci cd": "ci/cd",
    "rest apis": "rest api",
    "restful apis": "rest api",
    "nodejs": "node.js",
    "reactjs": "react",
    "vuejs": "vue.js",
    "nextjs": "next.js",
    "golang": "go",
}


@lru_cache(maxsize=1)
def load_skills_vocab() -> tuple[str, ...]:
    """Load the committed skills vocabulary from data/skills_vocab.txt."""
    if not SKILLS_VOCAB_PATH.exists():
        return ()
    terms = [
        line.strip().lower()
        for line in SKILLS_VOCAB_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    return tuple(dict.fromkeys(terms))


@lru_cache(maxsize=1)
def _compiled_skill_regex() -> re.Pattern[str]:
    terms = set(load_skills_vocab()) | set(SKILL_ALIASES.keys())
    # Sort longest-first so multiword phrases match before single tokens
    ordered = sorted(terms, key=len, reverse=True)
    escaped = [re.escape(t) for t in ordered if t]
    pattern = r"(?<![A-Za-z0-9_+#])(?:" + "|".join(escaped) + r")(?![A-Za-z0-9_+#])"
    return re.compile(pattern, re.IGNORECASE)


def extract_serving_skills(text: str) -> set[str]:
    """Extract canonical skill terms from text using word-boundary matching + aliases."""
    if not text:
        return set()
    vocab_set = set(load_skills_vocab())
    found: set[str] = set()
    for match in _compiled_skill_regex().finditer(text):
        raw_tok = match.group(0).lower()
        canonical = SKILL_ALIASES.get(raw_tok, raw_tok)
        if canonical in vocab_set or raw_tok in SKILL_ALIASES:
            found.add(canonical)
    return found
