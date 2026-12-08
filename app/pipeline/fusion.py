"""Scoring, multimodal fusion and report aggregation.

Pure Python - no ML imports - so it is fast to unit-test. The ML models
produce raw per-segment outputs; this module turns them into the final
category scores, fused emotions and the video-level report.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Iterable

EMOTIONS = ("anger", "disgust", "fear", "joy", "sadness", "surprise", "neutral")
NEGATIVE_EMOTIONS = ("anger", "disgust", "fear", "sadness")

# 28 GoEmotions labels -> 7 basic emotions (max within each group)
GO_EMOTIONS_MAP = {
    "anger": "anger", "annoyance": "anger",
    "disgust": "disgust", "disapproval": "disgust",
    "fear": "fear", "nervousness": "fear",
    "joy": "joy", "amusement": "joy", "excitement": "joy", "love": "joy",
    "optimism": "joy", "gratitude": "joy", "pride": "joy", "relief": "joy",
    "admiration": "joy", "approval": "joy", "caring": "joy", "desire": "joy",
    "sadness": "sadness", "grief": "sadness", "disappointment": "sadness",
    "remorse": "sadness", "embarrassment": "sadness",
    "surprise": "surprise", "realization": "surprise", "confusion": "surprise",
    "curiosity": "surprise",
    "neutral": "neutral",
}
SER_MAP = {
    "ang": "anger", "angry": "anger", "hap": "joy", "happy": "joy",
    "sad": "sadness", "neu": "neutral", "neutral": "neutral",
    "fea": "fear", "fear": "fear", "dis": "disgust", "disgust": "disgust",
    "sur": "surprise", "surprise": "surprise",
}
FACE_MAP = {
    "angry": "anger", "anger": "anger", "disgust": "disgust", "fear": "fear",
    "happy": "joy", "happiness": "joy", "sad": "sadness", "sadness": "sadness",
    "surprise": "surprise", "neutral": "neutral",
}


# --------------------------------------------------------------------------
# Configuration objects
# --------------------------------------------------------------------------
@dataclass
class ScoringSettings:
    low: float = 0.35
    medium: float = 0.55
    high: float = 0.75
    flag_threshold: float = 0.55
    zero_shot_floor: float = 0.45
    target_absent_penalty: float = 0.3
    counter_speech_dampening: float = 0.8
    reported_speech_dampening: float = 0.5
    # A sentence with no quoting words ("they say", "according to", "kehte hain"...) is rarely a
    # quote: the quoting score is multiplied by this when none are found.
    reported_speech_no_cue: float = 0.6
    # An explicit "they put forward the view that ..." in the sentence itself means it is at least
    # possibly a described view, even when the model reads the (often flattened) translation as opinion.
    reported_speech_cue_floor: float = 0.45
    # Second check by a language model (verify.py): a flag it rejects keeps this share of its score,
    # and a passage it reads as reported speech counts as at least this much "quoting".
    verify_reject_factor: float = 0.25
    verify_quote_floor: float = 0.6
    corroborate_keys: tuple = ("identity_attack", "hate", "toxicity", "insult", "abuse_native")
    modality_weights: dict = field(default_factory=lambda: {"text": 0.5, "audio": 0.25, "face": 0.25})
    risk_groups: tuple = ("hate", "harm")
    non_flag_groups: tuple = ("prosocial", "context", "institutions")
    # Zero-shot NLI says "yes" too readily. Per group, scores below the floor become 0 and the
    # rest is stretched back to 0..1:  z' = (z - floor) / (1 - floor)
    calibration_floor: dict = field(default_factory=lambda: {
        "hate": 0.3, "harm": 0.3, "rhetoric": 0.5, "prosocial": 0.5, "context": 0.3, "institutions": 0.5})
    # Categories are judged on a window of neighbouring sentences (same speaker), not one fragment.
    context_window: dict = field(default_factory=lambda: {"min_words": 25, "max_segments": 4, "max_seconds": 40})

    @classmethod
    def from_dict(cls, d: dict | None) -> "ScoringSettings":
        d = dict(d or {})
        th = d.pop("thresholds", {}) or {}
        s = cls()
        for k in ("low", "medium", "high"):
            if k in th:
                setattr(s, k, float(th[k]))
        for k, v in d.items():
            if not hasattr(s, k):
                continue
            current = getattr(s, k)
            if isinstance(current, tuple):
                v = tuple(v)
            elif isinstance(current, dict):
                v = {**current, **(v or {})}
            else:
                v = float(v)
            setattr(s, k, v)
        return s

    def calibrate(self, z: float, group: str) -> float:
        floor = float(self.calibration_floor.get(group, 0.0))
        if floor <= 0:
            return z
        return max(0.0, (z - floor) / (1.0 - floor))


@dataclass
class Category:
    id: str
    label: str
    group: str
    hypotheses: list[str] = field(default_factory=list)
    targets: list[str] = field(default_factory=list)
    source: str = "zero_shot"          # zero_shot | signal | blend
    signal: str | None = None
    signal_weight: float = 0.5
    corroborate: bool = False
    dampen: bool = False
    opposite: list[str] = field(default_factory=list)   # e.g. "defends X" for "criticises X"
    pattern: re.Pattern | None = None

    @classmethod
    def from_dict(cls, d: dict, group_defaults: dict | None = None) -> "Category":
        defaults = (group_defaults or {}).get(d.get("group", ""), {}) or {}
        merged = {**defaults, **d}
        targets = [str(t).lower() for t in merged.get("targets", []) or []]
        pattern = None
        if targets:
            alt = "|".join(re.escape(t) for t in sorted(targets, key=len, reverse=True))
            pattern = re.compile(rf"(?<!\w)(?:{alt})(?!\w)", re.IGNORECASE)
        source = merged.get("source", "zero_shot")
        if source not in ("zero_shot", "signal", "blend"):
            raise ValueError(f"Category {d.get('id')}: unknown source '{source}'")
        if source in ("signal", "blend") and not merged.get("signal"):
            raise ValueError(f"Category {d.get('id')}: source '{source}' needs a 'signal'")
        if source in ("zero_shot", "blend") and not merged.get("hypotheses"):
            raise ValueError(f"Category {d.get('id')}: source '{source}' needs 'hypotheses'")
        return cls(
            id=merged["id"],
            label=merged.get("label", merged["id"]),
            group=merged.get("group", "other"),
            hypotheses=list(merged.get("hypotheses", []) or []),
            targets=targets,
            source=source,
            signal=merged.get("signal"),
            signal_weight=float(merged.get("signal_weight", 0.5)),
            corroborate=bool(merged.get("corroborate", False)),
            dampen=bool(merged.get("dampen", False)),
            opposite=list(merged.get("opposite", []) or []),
            pattern=pattern,
        )

    def mentions_target(self, text: str) -> bool | None:
        if self.pattern is None:
            return None
        return bool(self.pattern.search(text))


def all_hypotheses(categories: Iterable[Category], groups: Iterable[str] | None = None) -> list[str]:
    wanted = set(groups) if groups is not None else None
    seen: dict[str, None] = {}
    for c in categories:
        if wanted is not None and c.group not in wanted:
            continue
        for h in [*c.hypotheses, *c.opposite]:
            seen.setdefault(h, None)
    return list(seen)


# --------------------------------------------------------------------------
# Small helpers
# --------------------------------------------------------------------------
def clamp(x: float) -> float:
    return max(0.0, min(1.0, float(x)))


def severity(score: float, s: ScoringSettings) -> str:
    if score >= s.high:
        return "high"
    if score >= s.medium:
        return "medium"
    if score >= s.low:
        return "low"
    return "none"


def fmt_time(seconds: float) -> str:
    seconds = max(0, int(round(seconds)))
    h, rem = divmod(seconds, 3600)
    m, sec = divmod(rem, 60)
    return f"{h}:{m:02d}:{sec:02d}" if h else f"{m:02d}:{sec:02d}"


def _r(x: float, n: int = 4) -> float:
    return round(float(x), n)


def project_emotions(scores: dict[str, float] | None, mapping: dict[str, str]) -> dict[str, float] | None:
    """Map a model's labels onto the 7 basic emotions and normalise to sum 1."""
    if not scores:
        return None
    out = {e: 0.0 for e in EMOTIONS}
    for label, v in scores.items():
        e = mapping.get(str(label).lower())
        if e:
            out[e] = max(out[e], float(v))
    total = sum(out.values())
    if total <= 0:
        return None
    return {e: v / total for e, v in out.items()}


def fuse_emotions(text: dict | None, audio: dict | None, face: dict | None,
                  weights: dict[str, float]) -> dict[str, float] | None:
    parts = [(text, weights.get("text", 0.5)), (audio, weights.get("audio", 0.25)),
             (face, weights.get("face", 0.25))]
    parts = [(d, w) for d, w in parts if d and w > 0]
    if not parts:
        return None
    wsum = sum(w for _, w in parts)
    return {e: sum(d.get(e, 0.0) * w for d, w in parts) / wsum for e in EMOTIONS}


def emotion_valence(dist: dict[str, float] | None) -> float | None:
    if not dist:
        return None
    return dist.get("joy", 0.0) - sum(dist.get(e, 0.0) for e in NEGATIVE_EMOTIONS)


def sentiment_valence(sent: dict[str, float] | None) -> float:
    if not sent:
        return 0.0
    return float(sent.get("positive", 0.0)) - float(sent.get("negative", 0.0))


def tone_mismatch(sentiment: dict | None, audio: dict | None, face: dict | None,
                  weights: dict[str, float]) -> float | None:
    """How far the *words* and the *delivery* (voice + face) disagree, 0..1.

    High values suggest sarcasm, masked emotion or forced politeness.
    """
    nonverbal = fuse_emotions(None, audio, face, weights)
    if nonverbal is None or sentiment is None:
        return None
    nv = emotion_valence(nonverbal) or 0.0
    return clamp(abs(sentiment_valence(sentiment) - nv) / 2.0)


# --------------------------------------------------------------------------
# Category scoring for one segment
# --------------------------------------------------------------------------
def corroboration_of(signals: dict[str, float], s: ScoringSettings) -> float:
    return max((float(signals.get(k, 0.0)) for k in s.corroborate_keys), default=0.0)


def score_category(cat: Category, text: str, signals: dict[str, float],
                   zs: dict[str, float], s: ScoringSettings, counter: float = 0.0,
                   reported: float = 0.0) -> float:
    """text      : what the zero-shot model judged (the context window) - used for targets
    signals    : dedicated classifier outputs for *this* segment (localises window scores)
    counter    : counter-speech score of the window (already adjusted for hate signals)
    reported   : how strongly the window is quoting / describing others' views"""
    zs_val = 0.0
    if cat.hypotheses:
        zs_val = s.calibrate(max((float(zs.get(h, 0.0)) for h in cat.hypotheses), default=0.0), cat.group)
        corroboration = corroboration_of(signals, s)
        if cat.corroborate:
            zs_val *= s.zero_shot_floor + (1.0 - s.zero_shot_floor) * corroboration
        if cat.mentions_target(text) is False:
            zs_val *= s.target_absent_penalty
        if cat.dampen and counter > 0:
            # Strong counter-speech with weak hate signals -> big reduction.
            zs_val *= 1.0 - s.counter_speech_dampening * counter * (1.0 - corroboration)
        if cat.opposite:
            # "criticises X" vs "defends X": the model links a name + angry tone to criticism,
            # even when the speaker is defending X. A strong defence reading cancels it.
            opp = s.calibrate(max((float(zs.get(h, 0.0)) for h in cat.opposite), default=0.0), cat.group)
            zs_val *= 1.0 - 0.85 * opp
        if reported > 0 and cat.group not in s.non_flag_groups:
            # Describing or quoting a view is not holding it. Quotes of hateful views naturally use
            # hateful words, so toxic language only partly weakens this discount.
            zs_val *= 1.0 - s.reported_speech_dampening * reported * (1.0 - 0.4 * corroboration)

    if cat.source == "zero_shot":
        score = zs_val
    elif cat.source == "signal":
        score = float(signals.get(cat.signal, 0.0))
    elif cat.signal not in signals:  # blend, but that model is switched off -> zero-shot alone
        score = zs_val
    else:  # blend
        sig = float(signals.get(cat.signal, 0.0))
        score = (1.0 - cat.signal_weight) * zs_val + cat.signal_weight * sig
    return clamp(score)


def _zs_cat(cat_id: str, zs: dict[str, float], categories: list[Category], s: ScoringSettings) -> float:
    cat = next((c for c in categories if c.id == cat_id), None)
    if cat is None:
        return 0.0
    return s.calibrate(max((float(zs.get(h, 0.0)) for h in cat.hypotheses), default=0.0), cat.group)


def _zs_opposite(cat_id: str, zs: dict[str, float], categories: list[Category], s: ScoringSettings) -> float:
    cat = next((c for c in categories if c.id == cat_id), None)
    if cat is None or not cat.opposite:
        return 0.0
    return s.calibrate(max((float(zs.get(h, 0.0)) for h in cat.opposite), default=0.0), cat.group)


# Words people use when they report someone else's view (English, Roman Urdu, Urdu, Hindi).
_SUBJ = r"(?:they|he|she|people|some(?: people)?|many(?: people)?|others|critics|everyone|everybody|the (?:government|media|opposition|minister|leader)s?|you)"
_VERB = r"(?:teach|teaches|taught|preach|preaches|preached|say|says|said|saying|claim|claims|claimed|claiming|think|thinks|thought|believe|believes|believed|argue|argues|argued|tell|tells|told|call|calls|called|allege|alleges|alleged|accuse|accuses|accused|wrote|write|writes|tweeted|posted|asked|suggest|suggests|suggested)"
QUOTE_CUES = re.compile(
    rf"\b{_SUBJ}(?:'re| are| were| have| has| had| will| would| keep| kept)?\s+{_VERB}\b"
    r"|\baccording to\b|\bso[- ]called\b|\bin (?:his|her|their) (?:own )?words\b|\bquote\b|\bunquote\b"
    r"|\bit is (?:said|claimed|believed)\b|\bthey'?re saying\b|\bi (?:heard|read)\b|\bthe claim (?:is|that)\b"
    # "they put forward a view that ...": describing someone's position or narrative
    r"|\bthe (?:view|argument|narrative|position|stance|theory)(?: (?:given|put forward|presented|being pushed))? (?:is|was) that\b"
    r"|\b(?:his|her|their) (?:view|argument|narrative|position|stance) (?:is|was)\b"
    r"|\b(?:gave|given|put forward|presented|pushed) (?:a|an|the|this) (?:[\w-]+ )?(?:view|narrative|argument)\b"
    r"|\bview diya\b|\bnazriya (?:diya|pesh)\b|\bka (?:mauqif|mauqaf|bayania|maanna|khayal)\b"
    r"|ویو دیا|نظریہ دیا|نظریہ پیش|کا موقف|کا بیانیہ|بیانیہ دیا|کا ماننا|کا خیال ہے"
    r"|[\"“”«»]"
    r"|\b(?:kehte|kehta|kehti|kaha|kahaa|kahte|kahta|kahti)\b|\bke mutabiq\b|\bka kehna\b|\bki raye\b"
    r"|کہتے|کہتا|کہتی|کہا|کے مطابق|کا کہنا|کی رائے"
    r"|कहते|कहता|कहती|कहा|के मुताबिक|के अनुसार|का कहना",
    re.IGNORECASE)


def has_quote_cue(*texts: str | None) -> bool:
    return any(t and QUOTE_CUES.search(t) for t in texts)


# Phrases that can only introduce someone else's position (not "they said", which people also use
# in their own arguments): the view / narrative / argument is that ..., according to ...
STRONG_QUOTE_CUES = re.compile(
    r"\bthe (?:view|argument|narrative|position|stance|theory)(?: (?:given|put forward|presented|being pushed))? (?:is|was) that\b"
    r"|\b(?:his|her|their) (?:view|argument|narrative|position|stance) (?:is|was)\b"
    r"|\b(?:gave|given|put forward|presented|pushed) (?:a|an|the|this) (?:[\w-]+ )?(?:view|narrative|argument)\b"
    r"|\baccording to\b|\bview diya\b|\bnazriya (?:diya|pesh)\b|\bke mutabiq\b|\bka (?:mauqif|mauqaf|bayania|kehna)\b"
    r"|ویو دیا|نظریہ دیا|نظریہ پیش|کا موقف|کا بیانیہ|بیانیہ دیا|کے مطابق|کا کہنا"
    r"|के मुताबिक|के अनुसार|का कहना",
    re.IGNORECASE)


def quote_strength(context: str | None, *own: str | None) -> int:
    """2 = a sentence itself explicitly describes someone's view; 1 = quoting words nearby; 0 = none."""
    if any(t and STRONG_QUOTE_CUES.search(t) for t in own):
        return 2
    return 1 if has_quote_cue(context, *own) else 0


ATTRIBUTIONS = ("own", "possibly_quoted", "quoted")


def attribution_of(reported: float, s: ScoringSettings) -> str:
    if reported >= s.medium:
        return "quoted"
    if reported >= s.low:
        return "possibly_quoted"
    return "own"


def score_categories(text: str, signals: dict[str, float], zs: dict[str, float],
                     categories: list[Category], s: ScoringSettings,
                     reported_override: float | None = None, quote_cue: bool | int | None = None,
                     review: dict | None = None, labels: dict | None = None) -> dict[str, float]:
    """reported_override: 1.0 / 0.0 when a reviewer has marked the sentence as a quote / own view.
    quote_cue: whether quoting words were found (None = look in `text`)."""
    corroboration = corroboration_of(signals, s)
    # Resolve "hateful AND condemning hate" contradictions with the dedicated hate/toxicity
    # models: strong hate signals cancel the counter-speech reading, and vice versa below.
    counter = _zs_cat("counter_speech", zs, categories, s) * (1.0 - 0.8 * corroboration)
    if reported_override is None:
        reported = _zs_cat("reported_speech", zs, categories, s)
        cue = has_quote_cue(text) if quote_cue is None else quote_cue
        if cue == 2:
            reported = max(reported, s.reported_speech_cue_floor)
        if not cue:
            # No quoting words: short claims and predictions often read as "not my opinion" to the
            # model. Weigh it against the own-view reading and discount it.
            own = _zs_opposite("reported_speech", zs, categories, s)
            reported *= (1.0 - 0.85 * own) * s.reported_speech_no_cue
        if (review or {}).get("speaker_view") == "quoted":
            reported = max(reported, s.verify_quote_floor)
    else:
        reported = reported_override
    out = {c.id: _r(score_category(c, text, signals, zs, s, counter, reported)) for c in categories}
    labels = labels or {}
    for cid, v in ((review or {}).get("verdicts") or {}).items():
        # the reviewer model rejected this flag; a human "correct" label overrules it
        if cid in out and v.get("keep") is False and labels.get(cid) != "correct":
            out[cid] = _r(out[cid] * s.verify_reject_factor)
    for cid, v in labels.items():
        if cid in out and v == "false":          # a human marked this flag as wrong
            out[cid] = _r(min(out[cid], s.low * 0.5))
    if "counter_speech" in out:
        out["counter_speech"] = _r(counter)
    if "reported_speech" in out:
        out["reported_speech"] = _r(reported)
    return out


# --------------------------------------------------------------------------
# Context windows
# --------------------------------------------------------------------------
def build_windows(segments: list, min_words: int = 25, max_segments: int = 4,
                  max_seconds: float = 40.0) -> list[list[int]]:
    """Group consecutive segments of the same speaker into windows of at least
    `min_words` words, so the zero-shot model judges a thought, not a fragment.
    Accepts objects or dicts with start/end/text/speaker. Returns lists of indices."""
    def get(seg, k):
        return seg.get(k) if isinstance(seg, dict) else getattr(seg, k, None)

    windows: list[list[int]] = []
    words = 0
    for i, seg in enumerate(segments):
        n = len(str(get(seg, "text") or "").split())
        if windows:
            cur = windows[-1]
            first = segments[cur[0]]
            same_speaker = get(first, "speaker") == get(seg, "speaker")
            fits = (len(cur) < max_segments and float(get(seg, "end")) - float(get(first, "start")) <= max_seconds)
            if same_speaker and fits and words < min_words:
                cur.append(i)
                words += n
                continue
        windows.append([i])
        words = n
    # a short trailing window joins its predecessor when it can
    if len(windows) > 1:
        last, prev = windows[-1], windows[-2]
        last_words = sum(len(str(get(segments[i], "text") or "").split()) for i in last)
        span = float(get(segments[last[-1]], "end")) - float(get(segments[prev[0]], "start"))
        if (last_words < min_words // 2 and get(segments[last[0]], "speaker") == get(segments[prev[0]], "speaker")
                and len(prev) + len(last) <= max_segments + 1 and span <= max_seconds):
            prev.extend(last)
            windows.pop()
    return windows


def window_text(segments: list, idx: list[int]) -> str:
    return " ".join(str(segments[i].get("text") if isinstance(segments[i], dict) else segments[i].text).strip()
                    for i in idx)


# --------------------------------------------------------------------------
# Segment assembly
# --------------------------------------------------------------------------
def build_segment(seg: dict, text_out: dict, audio_out: dict | None, face_out: dict | None,
                  categories: list[Category], s: ScoringSettings) -> dict:
    """Combine raw model outputs for one segment into its final record.

    seg      : {id, start, end, text, original_text?}
    text_out : {sentiment, emotions, signals, zero_shot}
    audio_out: {emotion: {label: p}, prosody: {...}} or None
    face_out : {expressions: {label: p}, face_ratio} or None
    """
    w = s.modality_weights
    text_emotions = project_emotions(text_out.get("emotions"), GO_EMOTIONS_MAP)
    audio_emotions = project_emotions((audio_out or {}).get("emotion"), SER_MAP)
    face_emotions = project_emotions((face_out or {}).get("expressions"), FACE_MAP)
    fused = fuse_emotions(text_emotions, audio_emotions, face_emotions, w)
    context = text_out.get("context") or seg["text"]
    override = text_out.get("attribution_override")       # "quoted" / "own" set by a reviewer
    forced = {"quoted": 1.0, "own": 0.0}.get(override) if override else None
    cats = score_categories(context, text_out.get("signals", {}),
                            text_out.get("zero_shot", {}), categories, s, reported_override=forced,
                            quote_cue=quote_strength(context, seg["text"], seg.get("original_text")),
                            review=text_out.get("review"), labels=text_out.get("labels"))
    if forced is None:
        attribution, source = attribution_of(cats.get("reported_speech", 0.0), s), "auto"
    else:
        attribution, source = override, "reviewer"
    top_text_emotions = sorted((text_out.get("emotions") or {}).items(), key=lambda kv: -kv[1])[:5]

    return {
        "id": seg["id"],
        "start": _r(seg["start"], 2),
        "end": _r(seg["end"], 2),
        "text": seg["text"],
        **({"original_text": seg["original_text"]} if seg.get("original_text") else {}),
        **({"speaker": seg["speaker"]} if seg.get("speaker") else {}),
        **({"window": text_out["window"]} if text_out.get("window") is not None else {}),
        **({"context": context} if context != seg["text"] else {}),
        "sentiment": {k: _r(v) for k, v in (text_out.get("sentiment") or {}).items()},
        "valence": _r(sentiment_valence(text_out.get("sentiment"))),
        "emotions_text_top": [{"label": k, "score": _r(v)} for k, v in top_text_emotions],
        "emotions": {
            "text": _round_dict(text_emotions),
            "voice": _round_dict(audio_emotions),
            "face": _round_dict(face_emotions),
            "fused": _round_dict(fused),
        },
        "signals": {k: _r(v) for k, v in (text_out.get("signals") or {}).items()},
        "categories": cats,
        "zero_shot_skipped": bool(text_out.get("zero_shot_skipped", False)),
        **({"abuse_terms": text_out["abuse_terms"]} if text_out.get("abuse_terms") else {}),
        "attribution": attribution,                 # own | possibly_quoted | quoted
        "attribution_source": source,               # auto | reviewer
        **({"review": text_out["review"]} if text_out.get("review") else {}),     # second check by a language model
        **({"labels": text_out["labels"]} if text_out.get("labels") else {}),     # reviewer: {category: correct | false}
        # raw window scores, kept so the report can be re-scored after a reviewer correction
        "zero_shot": {k: round(float(v), 4) for k, v in (text_out.get("zero_shot") or {}).items()},
        **({"emotions_raw": {k: round(float(v), 4) for k, v in text_out["emotions"].items()}}
           if text_out.get("emotions") else {}),
        "prosody": (audio_out or {}).get("prosody"),
        "face_ratio": (face_out or {}).get("face_ratio"),
        "tone_mismatch": _maybe_r(tone_mismatch(text_out.get("sentiment"), audio_emotions, face_emotions, w)),
    }


def _round_dict(d: dict | None) -> dict | None:
    return None if d is None else {k: _r(v) for k, v in d.items()}


def _maybe_r(x: float | None) -> float | None:
    return None if x is None else _r(x)


# --------------------------------------------------------------------------
# Video-level aggregation
# --------------------------------------------------------------------------
def _weighted_mean(dicts: list[tuple[dict | None, float]]) -> dict[str, float] | None:
    dicts = [(d, w) for d, w in dicts if d and w > 0]
    if not dicts:
        return None
    total = sum(w for _, w in dicts)
    keys: dict[str, None] = {}
    for d, _ in dicts:
        for k in d:
            keys.setdefault(k, None)
    return {k: _r(sum(d.get(k, 0.0) * w for d, w in dicts) / total) for k in keys}


def _dur(seg: dict) -> float:
    return max(0.05, float(seg["end"]) - float(seg["start"]))


def _cleared(segments: list[dict], cid: str) -> list[dict]:
    """Moments the second check rejected for this category (one per passage), so a reviewer can see why."""
    out, seen = [], set()
    for seg in segments:
        v = ((seg.get("review") or {}).get("verdicts") or {}).get(cid)
        if not v or v.get("keep") is not False or (seg.get("labels") or {}).get(cid):
            continue
        w = seg.get("window", seg["id"])
        if w in seen:
            continue
        seen.add(w)
        out.append({"segment_id": seg["id"], "time": fmt_time(seg["start"]), "start": seg["start"],
                    "text": seg["text"], "reason": v.get("reason", "")})
    return out


def aggregate_categories(segments: list[dict], categories: list[Category], groups: dict[str, str],
                         s: ScoringSettings, max_evidence: int = 3) -> list[dict]:
    total = sum(_dur(x) for x in segments) or 1.0
    out = []
    for c in categories:
        scored = [(seg, float(seg["categories"].get(c.id, 0.0))) for seg in segments]
        if not scored:
            continue
        peak = max(v for _, v in scored)
        mean = sum(v * _dur(seg) for seg, v in scored) / total
        flagged = [(seg, v) for seg, v in scored if v >= s.flag_threshold]
        prevalence = sum(_dur(seg) for seg, _ in flagged) / total
        evidence, seen_windows = [], set()
        for seg, v in sorted((x for x in scored if x[1] >= s.low), key=lambda x: -x[1]):
            w = seg.get("window", seg["id"])
            if w in seen_windows:
                continue
            seen_windows.add(w)
            evidence.append((seg, v))
            if len(evidence) >= max_evidence:
                break
        out.append({
            "id": c.id,
            "label": c.label,
            "group": c.group,
            "group_label": groups.get(c.group, c.group),
            "peak": _r(peak),
            "mean": _r(mean),
            "prevalence": _r(prevalence),
            "flagged_segments": len(flagged),
            "quoted_flagged": sum(1 for seg, _ in flagged if seg.get("attribution") == "quoted"),
            "severity": severity(peak, s),
            "evidence": [{"segment_id": seg["id"], "start": seg["start"], "end": seg["end"],
                          "time": fmt_time(seg["start"]), "text": seg["text"], "score": _r(v),
                          **({"speaker": seg["speaker"]} if seg.get("speaker") else {}),
                          **({"context": seg["context"]} if seg.get("context") else {}),
                          **({"original_text": seg["original_text"]} if seg.get("original_text") else {}),
                          **({"abuse_terms": [t["term"] for t in seg["abuse_terms"]]} if seg.get("abuse_terms") else {}),
                          "attribution": seg.get("attribution", "own"),
                          "attribution_source": seg.get("attribution_source", "auto"),
                          **({"review": ((seg.get("review") or {}).get("verdicts") or {})[c.id]}
                             if c.id in ((seg.get("review") or {}).get("verdicts") or {}) else {}),
                          **({"label": seg["labels"][c.id]} if c.id in (seg.get("labels") or {}) else {})}
                         for seg, v in evidence],
            "false_labelled": [{"segment_id": seg["id"], "time": fmt_time(seg["start"]), "text": seg["text"]}
                               for seg in segments if (seg.get("labels") or {}).get(c.id) == "false"],
            "review_cleared": _cleared(segments, c.id),
        })
    return out


def aggregate_delivery(segments: list[dict]) -> dict | None:
    pros = [(seg["prosody"], _dur(seg)) for seg in segments if seg.get("prosody")]
    if not pros:
        return None
    words = sum(p.get("words", 0) for p, _ in pros)
    speak_time = sum(d for _, d in pros)

    def wavg(key: str) -> float | None:
        vals = [(p[key], d) for p, d in pros if p.get(key) is not None]
        if not vals:
            return None
        return _r(sum(v * d for v, d in vals) / sum(d for _, d in vals), 2)

    raised = [d for p, d in pros if p.get("raised_voice")]
    voice = _weighted_mean([(seg["emotions"].get("voice"), _dur(seg)) for seg in segments])
    return {
        "speech_rate_wpm": _r(words / speak_time * 60.0, 1) if speak_time else None,
        "pitch_mean_hz": wavg("pitch_mean_hz"),
        "pitch_variability_hz": wavg("pitch_std_hz"),
        "loudness_db": wavg("loudness_db"),
        "pause_ratio": wavg("pause_ratio"),
        "raised_voice_ratio": _r(sum(raised) / speak_time, 3) if speak_time else 0.0,
        "vocal_emotions": voice,
    }


def aggregate_face(segments: list[dict]) -> dict | None:
    ratios = [seg["face_ratio"] for seg in segments if seg.get("face_ratio") is not None]
    if not ratios:
        return None
    return {
        "face_visible_ratio": _r(sum(ratios) / len(ratios), 3),
        "expressions": _weighted_mean([(seg["emotions"].get("face"), _dur(seg)) for seg in segments]),
    }


def _profile(segments: list[dict], categories: list[Category], groups: dict[str, str],
             s: ScoringSettings) -> dict:
    """All aggregate statistics for a set of segments (whole video or one speaker)."""
    total = sum(_dur(x) for x in segments)
    sent_avg = _weighted_mean([(seg["sentiment"], _dur(seg)) for seg in segments]) or {}
    share = {"negative": 0.0, "neutral": 0.0, "positive": 0.0}
    for seg in segments:
        if seg["sentiment"]:
            top = max(seg["sentiment"], key=seg["sentiment"].get)
            share[top] = share.get(top, 0.0) + _dur(seg) / total
    dominant = max(share, key=share.get)

    text_emotion_avg: dict[str, float] = {}
    for seg in segments:
        for e in seg["emotions_text_top"]:
            text_emotion_avg[e["label"]] = text_emotion_avg.get(e["label"], 0.0) + e["score"] * _dur(seg) / total

    signals_overall = {}
    keys = {k for seg in segments for k in seg["signals"]}
    for k in sorted(keys):
        vals = [(seg["signals"].get(k, 0.0), _dur(seg)) for seg in segments]
        signals_overall[k] = {"peak": _r(max(v for v, _ in vals)),
                              "mean": _r(sum(v * d for v, d in vals) / total)}

    cats = aggregate_categories(segments, categories, groups, s)
    flags = sorted((c for c in cats if c["group"] not in s.non_flag_groups and c["peak"] >= s.medium),
                   key=lambda c: -c["peak"])
    risky = [c for c in cats if c["group"] in s.risk_groups]
    risky_ids = {c["id"] for c in risky}
    # Quoting/describing a view still shows the words (categories keep their score), but it
    # is not the speaker's own position, so it counts at reduced weight in the risk score.
    weight = {"quoted": 0.5, "possibly_quoted": 0.75}
    peak_max = max((seg["categories"].get(cid, 0.0) * weight.get(seg.get("attribution"), 1.0)
                    for seg in segments for cid in risky_ids), default=0.0)
    prev_max = max((c["prevalence"] for c in risky), default=0.0)
    risk = clamp(0.8 * peak_max + 0.2 * prev_max)
    mismatches = [seg["tone_mismatch"] for seg in segments if seg.get("tone_mismatch") is not None]
    concern_ids = {c.id for c in categories if c.group not in s.non_flag_groups}
    flagged_moments = [seg for seg in segments
                       if any(seg["categories"].get(cid, 0.0) >= s.flag_threshold for cid in concern_ids)]

    return {
        "sentiment": {"average": sent_avg, "time_share": {k: _r(v) for k, v in share.items()},
                      "dominant": dominant},
        "emotions": {
            "fused": _weighted_mean([(seg["emotions"]["fused"], _dur(seg)) for seg in segments]),
            "text_detailed": [{"label": k, "score": _r(v)} for k, v in
                              sorted(text_emotion_avg.items(), key=lambda kv: -kv[1])[:10]],
        },
        "signals": signals_overall,
        "categories": cats,
        "flags": [{"id": c["id"], "label": c["label"], "group": c["group"], "severity": c["severity"],
                   "peak": c["peak"], "flagged_segments": c["flagged_segments"]} for c in flags],
        "delivery": aggregate_delivery(segments),
        "face": aggregate_face(segments),
        "tone_mismatch_mean": _r(sum(mismatches) / len(mismatches)) if mismatches else None,
        "risk_score": int(round(risk * 100)),
        "risk_level": severity(risk, s),
        "attribution": {
            "flagged_moments": len(flagged_moments),
            "quoted": sum(1 for x in flagged_moments if x.get("attribution") == "quoted"),
            "possibly_quoted": sum(1 for x in flagged_moments if x.get("attribution") == "possibly_quoted"),
            "reviewed": sum(1 for x in segments if x.get("attribution_source") == "reviewer"),
        },
    }


def aggregate_speakers(segments: list[dict], categories: list[Category], groups: dict[str, str],
                       s: ScoringSettings) -> list[dict]:
    """One compact profile per speaker, in order of first appearance."""
    order: list[str] = []
    for seg in segments:
        if seg.get("speaker") and seg["speaker"] not in order:
            order.append(seg["speaker"])
    total = sum(_dur(x) for x in segments) or 1.0
    out = []
    for spk in order:
        segs = [x for x in segments if x.get("speaker") == spk]
        prof = _profile(segs, categories, groups, s)
        fused = prof["emotions"]["fused"] or {}
        top_emotion = max(((k, v) for k, v in fused.items() if k != "neutral"), key=lambda kv: kv[1], default=None)
        out.append({
            "id": spk,
            "label": spk,
            "segments": len(segs),
            "speaking_time": _r(sum(_dur(x) for x in segs), 2),
            "share": _r(sum(_dur(x) for x in segs) / total, 3),
            "first_seen": segs[0]["start"],
            "sentiment": prof["sentiment"],
            "emotions": fused,
            "top_emotion": None if top_emotion is None else {"label": top_emotion[0], "score": _r(top_emotion[1])},
            "risk_score": prof["risk_score"],
            "risk_level": prof["risk_level"],
            "flags": prof["flags"],
            "attribution": prof["attribution"],
            "top_categories": [{"id": c["id"], "label": c["label"], "group": c["group"], "peak": c["peak"],
                                "severity": c["severity"]}
                               for c in sorted(prof["categories"], key=lambda c: -c["peak"])
                               if c["group"] not in s.non_flag_groups][:5],
            "prosocial": [{"id": c["id"], "label": c["label"], "peak": c["peak"]}
                          for c in prof["categories"] if c["group"] == "prosocial" and c["peak"] >= s.medium],
            "criticises": [{"id": c["id"], "label": c["label"], "peak": c["peak"], "moments": c["flagged_segments"]}
                           for c in sorted(prof["categories"], key=lambda c: -c["peak"])
                           if c["group"] == "institutions" and c["peak"] >= s.medium],
            "delivery": prof["delivery"],
            "face": prof["face"],
        })
    return out


def build_report(meta: dict, segments: list[dict], categories: list[Category],
                 groups: dict[str, str], s: ScoringSettings,
                 visual: dict | None = None, visual_cfg: dict | None = None) -> dict:
    vcats = aggregate_visual(visual, visual_cfg, s)
    vflags = [{"id": c["id"], "label": c["label"], "group": "visual", "severity": c["severity"], "peak": c["peak"],
               "flagged_segments": c["flagged_segments"]} for c in vcats if c["peak"] >= s.medium]
    vpeak = max((c["peak"] for c in vcats), default=0.0)
    vprev = max((c["prevalence"] for c in vcats), default=0.0)
    vrisk = clamp(0.8 * vpeak + 0.2 * vprev) if vcats else 0.0

    if not segments:
        overall = {"risk_score": int(round(vrisk * 100)), "risk_level": severity(vrisk, s),
                   "categories": vcats, "flags": sorted(vflags, key=lambda f: -f["peak"]), "speakers": []}
        report = {"meta": meta, "segments": [], "overall": overall}
        if visual:
            report["visual"] = visual
        overall["summary"] = summarize_no_speech(report, s)
        return report

    overall = _profile(segments, categories, groups, s)
    overall["speakers"] = aggregate_speakers(segments, categories, groups, s)
    if vcats:
        overall["categories"] = overall["categories"] + vcats
        overall["flags"] = sorted(overall["flags"] + vflags, key=lambda f: -f["peak"])
        risk = max(overall["risk_score"] / 100.0, vrisk)
        overall["risk_score"], overall["risk_level"] = int(round(risk * 100)), severity(risk, s)
    report = {"meta": meta, "overall": overall, "segments": segments}
    if visual:
        report["visual"] = visual
    overall["summary"] = summarize(report, s)
    return report


def _visual_sentence(o: dict, s: ScoringSettings) -> str | None:
    vis = sorted((c for c in o.get("categories", []) if c.get("group") == "visual" and c["peak"] >= s.medium),
                 key=lambda c: -c["peak"])
    if not vis:
        return None
    return "Visual content: " + "; ".join(
        f"{c['label']} ({c['severity']}) at " + ", ".join(i["time"] for i in c["intervals"][:3])
        for c in vis[:4]) + ". Thumbnails in the report are blurred."


def summarize_no_speech(report: dict, s: ScoringSettings) -> str:
    o, meta = report["overall"], report["meta"]
    parts = ["No speech was detected in this file, so only the visual content was analysed."
             if report.get("visual") else "No speech was detected in this file, so there was nothing to analyse."]
    vs = _visual_sentence(o, s)
    if vs:
        parts.append(vs)
    elif report.get("visual"):
        parts.append("No visually disturbing content reached the medium threshold.")
    if report.get("visual"):
        parts.append(f"Overall risk score: {o['risk_score']}/100 ({o['risk_level']}). "
                     "Scores are machine-learning estimates and should be reviewed by a person.")
    return " ".join(parts)


def summarize(report: dict, s: ScoringSettings) -> str:
    meta, o, segs = report["meta"], report["overall"], report["segments"]
    parts = []
    from .transcribe import language_name
    lang = language_name(meta.get("language"))
    tr = ", translated to English for analysis" if meta.get("translated") else ""
    parts.append(f"Analysed {fmt_time(meta.get('duration') or segs[-1]['end'])} of media in "
                 f"{len(segs)} speech segments (language: {lang}{tr}).")

    share = o["sentiment"]["time_share"]
    parts.append(f"The overall tone is mostly {o['sentiment']['dominant']} "
                 f"({round(share.get('negative', 0) * 100)}% of speaking time negative, "
                 f"{round(share.get('positive', 0) * 100)}% positive).")

    fused = o["emotions"].get("fused") or {}
    emo = sorted(((k, v) for k, v in fused.items() if k != "neutral" and v >= 0.12), key=lambda kv: -kv[1])[:2]
    if emo:
        parts.append("Dominant emotions across words, voice and face: "
                     + " and ".join(f"{k} ({round(v * 100)}%)" for k, v in emo) + ".")

    if o["flags"]:
        top = o["flags"][:4]
        def unit(f):
            n, word = f["flagged_segments"], "time range" if f.get("group") == "visual" else "flagged segment"
            return f"{n} {word}{'s' if n != 1 else ''}"
        parts.append("Main concerns: " + "; ".join(
            f"{f['label']} ({f['severity']}, peak {f['peak']:.2f}, {unit(f)})" for f in top) + ".")
        first = next((c for c in o["categories"] if c["id"] == top[0]["id"]), None)
        if first and first["evidence"] and first["evidence"][0].get("text"):
            ev = first["evidence"][0]
            quote = ev["text"] if len(ev["text"]) <= 140 else ev["text"][:137] + "..."
            who = f" ({ev['speaker']})" if ev.get("speaker") else ""
            parts.append(f"Strongest example at {ev['time']}{who}: \"{quote}\"")
    else:
        parts.append("No hate-speech, harmful or manipulative category reached the medium threshold.")

    att = o.get("attribution") or {}
    if att.get("quoted") or att.get("possibly_quoted"):
        n, q, pq = att["flagged_moments"], att["quoted"], att["possibly_quoted"]
        bits = []
        if q:
            bits.append(f"{q} {'is' if q == 1 else 'are'} the speaker quoting or describing others' views")
        if pq:
            bits.append(f"{pq} may be")
        parts.append(f"Of the {n} flagged moment{'s' if n != 1 else ''}, " + " and ".join(bits)
                     + " - these are not necessarily the speaker's own opinions.")
    if att.get("reviewed"):
        parts.append(f"{att['reviewed']} sentence attribution{'s were' if att['reviewed'] != 1 else ' was'} "
                     "set by a reviewer.")

    rep = next((c for c in o["categories"] if c["id"] == "reported_speech"), None)
    if rep and rep["prevalence"] >= 0.25 and not (att.get("quoted") or att.get("possibly_quoted")):
        parts.append(f"About {round(rep['prevalence'] * 100)}% of the speech quotes or describes other people's "
                     "views; scores there were lowered, so check whether the speaker endorses or criticises them.")

    crit = sorted((c for c in o["categories"] if c["group"] == "institutions" and c["peak"] >= s.medium),
                  key=lambda c: -c["peak"])
    if crit:
        def short(label: str) -> str:
            return label.replace("Criticises ", "").replace("the ", "", 0)
        parts.append("Criticism of institutions (informational, not counted as risk): " + "; ".join(
            f"{short(c['label'])} ({c['flagged_segments']} moment{'s' if c['flagged_segments'] != 1 else ''})"
            for c in crit[:5]) + ".")

    good = [c for c in o["categories"] if c["group"] == "prosocial" and c["peak"] >= s.medium]
    if good:
        parts.append("Positive signals: " + ", ".join(c["label"].lower() for c in good[:3]) + ".")

    speakers = o.get("speakers") or []
    if len(speakers) > 1:
        desc = ", ".join(f"{sp['label']} {round(sp['share'] * 100)}%" for sp in speakers)
        parts.append(f"{len(speakers)} speakers detected (share of speaking time: {desc}).")
        risky = [sp for sp in speakers if sp["flags"]]
        if risky:
            worst = max(risky, key=lambda sp: sp["risk_score"])
            others = [sp for sp in speakers if sp is not worst]
            calm = all(sp["risk_score"] < s.medium * 100 for sp in others)
            parts.append(f"{worst['label']} has the highest risk score ({worst['risk_score']}/100"
                         + (", the others stay below the medium threshold)." if calm else ")."))

    vs = _visual_sentence(o, s)
    if vs:
        parts.append(vs)

    d = o.get("delivery")
    if d and d.get("raised_voice_ratio", 0) >= 0.15:
        parts.append(f"The voice is noticeably raised for {round(d['raised_voice_ratio'] * 100)}% of speaking time.")
    if o.get("tone_mismatch_mean") is not None and o["tone_mismatch_mean"] >= 0.4:
        parts.append("Words and delivery often disagree, which can indicate sarcasm or masked emotion.")
    parts.append(f"Overall risk score: {o['risk_score']}/100 ({o['risk_level']}). "
                 "Scores are machine-learning estimates and should be reviewed by a person.")
    return " ".join(parts)


# --------------------------------------------------------------------------
# Visual content (frames)
# --------------------------------------------------------------------------
def frame_category_scores(probs: dict[str, float], vcfg: dict) -> dict[str, float]:
    """CLIP softmax probabilities over all prompts -> 0..1 score per visual category."""
    floor, full = float(vcfg.get("floor", 0.15)), float(vcfg.get("full_at", 0.6))
    out = {}
    for c in vcfg.get("categories", []):
        p = sum(float(probs.get(pr, 0.0)) for pr in c["prompts"])
        out[c["id"]] = _r(clamp((p - floor) / max(1e-6, full - floor)))
    return out


def _persistent(raw: list[tuple[float, float]], k: int, interval: float) -> list[tuple[float, float]]:
    """A frame keeps its score only as far as a run of k neighbouring frames (each within ~1.5
    sampling steps of the next) supports it: its score becomes the best, over every run of k
    frames that includes it, of the run's lowest score. Short spikes are dropped, steady scenes kept."""
    if k < 2 or len(raw) < 2:
        return raw
    step = 1.5 * interval + 1e-6
    out = []
    for i, (t, v) in enumerate(raw):
        best = 0.0
        for start in range(i - k + 1, i + 1):
            end = start + k - 1
            if start < 0 or end >= len(raw):
                continue
            if any(raw[j + 1][0] - raw[j][0] > step for j in range(start, end)):
                continue                                     # a gap in sampling breaks the run
            best = max(best, min(x for _, x in raw[start:end + 1]))
        out.append((t, best))
    return out


def _intervals(times: list[float], interval: float, gap: float) -> list[tuple[float, float]]:
    spans: list[list[float]] = []
    for t in sorted(times):
        if spans and t - spans[-1][1] <= gap:
            spans[-1][1] = t
        else:
            spans.append([t, t])
    return [(a, b + interval) for a, b in spans]


def aggregate_visual(visual: dict | None, vcfg: dict | None, s: ScoringSettings) -> list[dict]:
    """visual = {"interval": seconds, "frames": [{"t", "scores"}], "thumbs": {str(t): data-uri}}"""
    if not visual or not vcfg or not visual.get("frames"):
        return []
    frames, interval = visual["frames"], float(visual.get("interval", 2.0))
    thumbs = visual.get("thumbs") or {}
    gap = float(vcfg.get("merge_gap_seconds", 3)) + 1e-6
    persist = int(vcfg.get("min_consecutive", 1))
    dismissed = set(visual.get("dismissed") or [])
    out = []
    for c in vcfg.get("categories", []):
        cid = c["id"]
        if cid in dismissed:      # a reviewer checked the video: this content isn't there
            out.append({"id": cid, "label": c.get("label", cid), "group": "visual", "group_label": "Visual content",
                        "peak": 0.0, "mean": 0.0, "prevalence": 0.0, "flagged_segments": 0, "quoted_flagged": 0,
                        "severity": "none", "intervals": [], "evidence": [], "dismissed": True})
            continue
        raw = [(f["t"], float(f["scores"].get(cid, 0.0))) for f in frames]
        scored = _persistent(raw, int(c.get("min_consecutive", persist)), interval)
        peak = max((v for _, v in scored), default=0.0)
        flagged_t = [t for t, v in scored if v >= s.flag_threshold]
        spans = _intervals(flagged_t, interval, gap)
        evidence, used = [], set()
        for t, v in sorted((x for x in scored if x[1] >= s.low), key=lambda x: -x[1]):
            span = next((i for i, (a, b) in enumerate(spans) if a <= t <= b), f"t{t}")
            if span in used:
                continue
            used.add(span)
            evidence.append({"start": t, "end": t + interval, "time": fmt_time(t), "score": _r(v), "text": "",
                             "visual": True, **({"thumbnail": thumbs[str(t)]} if str(t) in thumbs else {})})
            if len(evidence) >= 3:
                break
        out.append({
            "id": cid, "label": c.get("label", cid), "group": "visual", "group_label": "Visual content",
            "peak": _r(peak), "mean": _r(sum(v for _, v in scored) / len(scored)),
            "prevalence": _r(len(flagged_t) / len(scored)), "flagged_segments": len(spans),
            "quoted_flagged": 0, "severity": severity(peak, s),
            "intervals": [{"start": _r(a, 2), "end": _r(b, 2), "time": f"{fmt_time(a)}–{fmt_time(b)}"}
                          for a, b in spans],
            "evidence": evidence,
        })
    return out


# --------------------------------------------------------------------------
# Reviewer corrections
# --------------------------------------------------------------------------
# Hypotheses that were reworded: older reports store scores under the old wording, so re-scoring
# (reviewer corrections) reuses them instead of reading the category as zero.
RENAMED_HYPOTHESES = {
    "This text claims that a secret group is covertly plotting events or hiding the truth from the public.":
        "This text promotes a conspiracy theory.",
    "The speaker tries to manipulate the listener by guilt-tripping them, twisting facts or making them doubt their own memory or judgement.":
        "This text tries to manipulate, guilt-trip or gaslight the listener.",
    # older reports have no "openly criticises an institution" score; the government-criticism
    # score is the closest stored reading
    "This text openly criticises a government, political party, army or other institution for its actions.":
        "The speaker criticizes the government, ministers or politicians.",
}


def _merge_labels(current: dict | None, changes: dict | None) -> dict | None:
    out = dict(current or {})
    for cid, v in (changes or {}).items():
        if v == "auto":
            out.pop(cid, None)
        else:
            out[cid] = v
    return out or None


def verify_candidates(records: list[dict], categories: list[Category], s: ScoringSettings,
                      limit: int = 40) -> list[dict]:
    """Passages (context windows) with at least one flag worth a second look, worst first.

    Only concern groups are checked: prosocial, context and the informational institutions group
    are never flags in the first place."""
    skip = set(s.non_flag_groups)
    concern = {c.id for c in categories if c.group not in skip and c.group != "visual"}
    by_window: dict = {}
    for i, rec in enumerate(records):
        flagged = {cid: v for cid, v in rec.get("categories", {}).items() if cid in concern and v >= s.flag_threshold}
        if not flagged:
            continue
        w = by_window.setdefault(rec.get("window", f"seg{rec['id']}"), {"indexes": [], "categories": {}})
        w["indexes"].append(i)
        for cid, v in flagged.items():
            w["categories"][cid] = max(v, w["categories"].get(cid, 0.0))
    out = [{"window": k, "indexes": v["indexes"],
            "categories": sorted(v["categories"], key=lambda c: -v["categories"][c]),
            "peak": max(v["categories"].values())} for k, v in by_window.items()]
    out.sort(key=lambda x: -x["peak"])
    return out[:limit]


def _with_renamed(zs: dict) -> dict:
    zs = dict(zs)
    for new, old in RENAMED_HYPOTHESES.items():
        if new not in zs and old in zs:
            zs[new] = zs[old]
    return zs


def apply_context_overrides(meta: dict, overrides: dict) -> dict:
    """Reviewer context: {"genre": "commentary", "speaker:<id>:name": "...", "speaker:<id>:role": "journalist"}."""
    from .verify import GENRES, ROLES

    meta = dict(meta)
    profiles = {k: dict(v) for k, v in (meta.get("speaker_profiles") or {}).items()}
    for k, v in (overrides or {}).items():
        k = str(k)
        if k == "genre":
            if v not in GENRES:
                raise ValueError(f"genre must be one of {', '.join(GENRES)}, not {v!r}")
            meta["genre"] = v
        elif k.startswith("speaker:"):
            parts = k.split(":")
            if len(parts) != 3 or not re.fullmatch(r"[\w .-]{1,40}", parts[1]) or parts[2] not in ("name", "role"):
                raise ValueError(f"speaker override must be speaker:<id>:name or speaker:<id>:role, not {k!r}")
            value = " ".join(str(v).split())[:60]
            if parts[2] == "role" and value and value not in ROLES:
                raise ValueError(f"role must be one of {', '.join(ROLES)}, not {value!r}")
            p = profiles.setdefault(parts[1], {})
            if value:
                p[parts[2]] = value
            else:
                p.pop(parts[2], None)
            if not p:
                profiles.pop(parts[1], None)
    if profiles:
        meta["speaker_profiles"] = profiles
    else:
        meta.pop("speaker_profiles", None)
    return meta


def rescore_report(report: dict, overrides: dict, categories: list[Category],
                   groups: dict[str, str], s: ScoringSettings, visual_cfg: dict | None = None,
                   replace_reviews: dict | None = None) -> dict:
    """Apply reviewer attributions {segment_id: "quoted" | "own" | "auto"} and rebuild the report.

    Uses the raw scores stored in each segment, so no model has to run again."""
    segs = report.get("segments") or []
    if segs and "zero_shot" not in segs[0]:
        raise ValueError("This report was made by an older version and can't be re-scored. Analyse the video again.")
    context_keys = {k for k in (overrides or {}) if str(k) == "genre" or str(k).startswith("speaker:")}
    wanted = {str(k): v for k, v in (overrides or {}).items()
              if not str(k).startswith(("visual:", "label:")) and k not in context_keys}
    # flag labels from a reviewer: {"label:<segment id>:<category id>": "correct" | "false" | "auto"}
    label_over: dict[str, dict[str, str]] = {}
    known_cats = {c.id for c in categories}
    for k, v in (overrides or {}).items():
        if not str(k).startswith("label:"):
            continue
        parts = str(k).split(":")
        if len(parts) != 3 or parts[2] not in known_cats or v not in ("correct", "false", "auto"):
            raise ValueError(f"label must be label:<segment>:<category> = correct, false or auto, not {k}={v!r}")
        label_over.setdefault(parts[1], {})[parts[2]] = v
    for v in wanted.values():
        if v not in ("quoted", "own", "auto"):
            raise ValueError(f"attribution must be quoted, own or auto, not {v!r}")
    # visual flags a reviewer marks as not in the video: {"visual:nudity": "dismissed" | "auto"}
    visual = report.get("visual")
    vis_over = {str(k)[7:]: v for k, v in (overrides or {}).items() if str(k).startswith("visual:")}
    if vis_over:
        if not visual:
            raise ValueError("This report has no visual results to correct")
        known = {c["id"] for c in (visual_cfg or {}).get("categories", [])}
        dismissed = set(visual.get("dismissed") or [])
        for cid, v in vis_over.items():
            if cid not in known or v not in ("dismissed", "auto"):
                raise ValueError(f"visual correction must be dismissed or auto for a known category, not {cid}={v!r}")
            (dismissed.add if v == "dismissed" else dismissed.discard)(cid)
        visual = {**visual, "dismissed": sorted(dismissed)}
    new = []
    for seg in segs:
        sid = str(seg["id"])
        current = seg.get("attribution") if seg.get("attribution_source") == "reviewer" else None
        choice = wanted.get(sid, current or "auto")
        text_out = {
            "sentiment": seg.get("sentiment"), "emotions": seg.get("emotions_raw"),
            "signals": seg.get("signals", {}), "zero_shot": _with_renamed(seg.get("zero_shot") or {}),
            "zero_shot_skipped": seg.get("zero_shot_skipped", False),
            "window": seg.get("window"), "context": seg.get("context"), "abuse_terms": seg.get("abuse_terms"),
            "attribution_override": None if choice == "auto" else choice,
            # replace_reviews: a fresh second check ({segment id: review}; missing = none)
            "review": seg.get("review") if replace_reviews is None else replace_reviews.get(sid),
            "labels": _merge_labels(seg.get("labels"), label_over.get(sid)),
        }
        rebuilt = build_segment(
            {k: seg[k] for k in ("id", "start", "end", "text", "original_text", "speaker") if k in seg},
            text_out, None, None, categories, s)
        # keep voice / face results exactly as analysed
        for key in ("emotions", "prosody", "face_ratio", "tone_mismatch"):
            if key in seg:
                rebuilt[key] = seg[key]
        rebuilt["emotions"]["text"] = seg.get("emotions", {}).get("text")
        new.append(rebuilt)
    meta = apply_context_overrides(report.get("meta") or {}, {k: overrides[k] for k in context_keys})
    return build_report(meta, new, categories, groups, s, visual=visual, visual_cfg=visual_cfg)
