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
    target_absent_penalty: float = 0.6
    counter_speech_dampening: float = 0.8
    reported_speech_dampening: float = 0.5
    corroborate_keys: tuple = ("identity_attack", "hate", "toxicity", "insult")
    modality_weights: dict = field(default_factory=lambda: {"text": 0.5, "audio": 0.25, "face": 0.25})
    risk_groups: tuple = ("hate", "harm")
    non_flag_groups: tuple = ("prosocial", "context")
    # Zero-shot NLI says "yes" too readily. Per group, scores below the floor become 0 and the
    # rest is stretched back to 0..1:  z' = (z - floor) / (1 - floor)
    calibration_floor: dict = field(default_factory=lambda: {
        "hate": 0.3, "harm": 0.3, "rhetoric": 0.5, "prosocial": 0.5, "context": 0.3})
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
        for h in c.hypotheses:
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
        if reported > 0 and cat.group not in s.non_flag_groups:
            # Describing or quoting a view is not holding it - unless the language itself is hateful.
            zs_val *= 1.0 - s.reported_speech_dampening * reported * (1.0 - corroboration)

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


def score_categories(text: str, signals: dict[str, float], zs: dict[str, float],
                     categories: list[Category], s: ScoringSettings) -> dict[str, float]:
    corroboration = corroboration_of(signals, s)
    # Resolve "hateful AND condemning hate" contradictions with the dedicated hate/toxicity
    # models: strong hate signals cancel the counter-speech reading, and vice versa below.
    counter = _zs_cat("counter_speech", zs, categories, s) * (1.0 - 0.8 * corroboration)
    reported = _zs_cat("reported_speech", zs, categories, s)
    out = {c.id: _r(score_category(c, text, signals, zs, s, counter, reported)) for c in categories}
    if "counter_speech" in out:
        out["counter_speech"] = _r(counter)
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
    cats = score_categories(context, text_out.get("signals", {}),
                            text_out.get("zero_shot", {}), categories, s)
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
            "severity": severity(peak, s),
            "evidence": [{"segment_id": seg["id"], "start": seg["start"], "end": seg["end"],
                          "time": fmt_time(seg["start"]), "text": seg["text"], "score": _r(v),
                          **({"speaker": seg["speaker"]} if seg.get("speaker") else {}),
                          **({"context": seg["context"]} if seg.get("context") else {})}
                         for seg, v in evidence],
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
    peak_max = max((c["peak"] for c in risky), default=0.0)
    prev_max = max((c["prevalence"] for c in risky), default=0.0)
    risk = clamp(0.8 * peak_max + 0.2 * prev_max)
    mismatches = [seg["tone_mismatch"] for seg in segments if seg.get("tone_mismatch") is not None]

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
        "flags": [{"id": c["id"], "label": c["label"], "severity": c["severity"], "peak": c["peak"],
                   "flagged_segments": c["flagged_segments"]} for c in flags],
        "delivery": aggregate_delivery(segments),
        "face": aggregate_face(segments),
        "tone_mismatch_mean": _r(sum(mismatches) / len(mismatches)) if mismatches else None,
        "risk_score": int(round(risk * 100)),
        "risk_level": severity(risk, s),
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
            "top_categories": [{"id": c["id"], "label": c["label"], "group": c["group"], "peak": c["peak"],
                                "severity": c["severity"]}
                               for c in sorted(prof["categories"], key=lambda c: -c["peak"])
                               if c["group"] not in s.non_flag_groups][:5],
            "prosocial": [{"id": c["id"], "label": c["label"], "peak": c["peak"]}
                          for c in prof["categories"] if c["group"] == "prosocial" and c["peak"] >= s.medium],
            "delivery": prof["delivery"],
            "face": prof["face"],
        })
    return out


def build_report(meta: dict, segments: list[dict], categories: list[Category],
                 groups: dict[str, str], s: ScoringSettings) -> dict:
    if not segments:
        return {"meta": meta, "segments": [], "overall": {
            "summary": "No speech was detected in this file, so there was nothing to analyse.",
            "risk_score": 0, "risk_level": "none", "categories": [], "flags": [], "speakers": []}}

    overall = _profile(segments, categories, groups, s)
    overall["speakers"] = aggregate_speakers(segments, categories, groups, s)
    report = {"meta": meta, "overall": overall, "segments": segments}
    overall["summary"] = summarize(report, s)
    return report


def summarize(report: dict, s: ScoringSettings) -> str:
    meta, o, segs = report["meta"], report["overall"], report["segments"]
    parts = []
    lang = meta.get("language") or "unknown"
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
        parts.append("Main concerns: " + "; ".join(
            f"{f['label']} ({f['severity']}, peak {f['peak']:.2f}, {f['flagged_segments']} flagged segment"
            f"{'s' if f['flagged_segments'] != 1 else ''})" for f in top) + ".")
        first = next((c for c in o["categories"] if c["id"] == top[0]["id"]), None)
        if first and first["evidence"]:
            ev = first["evidence"][0]
            quote = ev["text"] if len(ev["text"]) <= 140 else ev["text"][:137] + "..."
            who = f" ({ev['speaker']})" if ev.get("speaker") else ""
            parts.append(f"Strongest example at {ev['time']}{who}: \"{quote}\"")
    else:
        parts.append("No hate-speech, harmful or manipulative category reached the medium threshold.")

    rep = next((c for c in o["categories"] if c["id"] == "reported_speech"), None)
    if rep and rep["prevalence"] >= 0.25:
        parts.append(f"About {round(rep['prevalence'] * 100)}% of the speech quotes or describes other people's "
                     "views; scores there were lowered, so check whether the speaker endorses or criticises them.")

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

    d = o.get("delivery")
    if d and d.get("raised_voice_ratio", 0) >= 0.15:
        parts.append(f"The voice is noticeably raised for {round(d['raised_voice_ratio'] * 100)}% of speaking time.")
    if o.get("tone_mismatch_mean") is not None and o["tone_mismatch_mean"] >= 0.4:
        parts.append("Words and delivery often disagree, which can indicate sarcasm or masked emotion.")
    parts.append(f"Overall risk score: {o['risk_score']}/100 ({o['risk_level']}). "
                 "Scores are machine-learning estimates and should be reviewed by a person.")
    return " ".join(parts)
