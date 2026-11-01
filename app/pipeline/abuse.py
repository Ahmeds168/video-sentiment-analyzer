"""Native-language abuse detection (Urdu, Roman Urdu, Punjabi, Hindi).

Whisper's English translation often softens or drops gaalis, so the terms in
config/abuse_lexicon.yaml are matched on the original-language transcript and
on typed text. Pure Python: no model, near-zero cost.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import yaml

# letters of Latin, Arabic-script (Urdu) and Devanagari, incl. combining marks
_WORD = r"0-9A-Za-z_À-ɏ؀-ۿݐ-ݿﭐ-﷿ﹰ-﻿ऀ-ॿ"
_ARABIC_FORMS = str.maketrans({"ي": "ی", "ى": "ی", "ك": "ک", "ه": "ہ", "ۀ": "ہ", "ة": "ہ"})
_DIACRITICS = re.compile(r"[ً-ٰٟۖ-ۭ‌‍‎‏]")


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFC", text or "").lower().translate(_ARABIC_FORMS)
    text = _DIACRITICS.sub("", text)
    return re.sub(r"\s+", " ", text)


def mask(term: str) -> str:
    """'harami' -> 'h****i' so reports don't repeat slurs in full."""
    chars = list(term.strip())
    if len(chars) <= 2:
        return chars[0] + "*" * (len(chars) - 1) if chars else ""
    return chars[0] + "*" * (len(chars) - 2) + chars[-1]


@dataclass
class Term:
    pattern: re.Pattern
    severity: str
    score: float


class AbuseLexicon:
    def __init__(self, terms: list[Term]):
        self.terms = terms

    @classmethod
    def from_file(cls, path: str | Path) -> "AbuseLexicon":
        with open(path, encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}
        scores = {"high": 0.95, "medium": 0.75, "low": 0.45, **(raw.get("severity_scores") or {})}
        terms = []
        for t in raw.get("terms") or []:
            sev = str(t.get("severity", "medium"))
            if sev not in scores:
                raise ValueError(f"abuse lexicon: unknown severity {sev!r} for {t.get('pattern')!r}")
            body = normalize(str(t["pattern"])).replace(" ", r"\s*")
            terms.append(Term(re.compile(rf"(?<![{_WORD}])(?:{body})(?![{_WORD}])", re.IGNORECASE),
                              sev, float(scores[sev])))
        return cls(terms)

    def scan(self, *texts: str | None) -> tuple[float, list[dict]]:
        """Return (score 0..1, matches). Score is the strongest term, nudged up when several
        distinct abusive terms appear."""
        found: dict[str, dict] = {}
        for text in texts:
            if not text:
                continue
            norm = normalize(text)
            for term in self.terms:
                for m in term.pattern.finditer(norm):
                    word = m.group(0)
                    if word not in found or found[word]["score"] < term.score:
                        found[word] = {"term": mask(word), "severity": term.severity, "score": term.score}
        if not found:
            return 0.0, []
        scores = sorted((f["score"] for f in found.values()), reverse=True)
        score = min(1.0, scores[0] + 0.03 * (len(scores) - 1))
        matches = sorted(found.values(), key=lambda f: -f["score"])
        return round(score, 4), matches


@lru_cache(maxsize=4)
def load_lexicon(path: str) -> AbuseLexicon:
    return AbuseLexicon.from_file(path)
