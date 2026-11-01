"""Accuracy safeguards added after the first real-video test."""
import pytest

from app.config import load_taxonomy
from app.pipeline import fusion
from app.pipeline.transcribe import Segment

TAX = load_taxonomy()
S = TAX.scoring


def cat(cid):
    return next(c for c in TAX.categories if c.id == cid)


def hyp(cid):
    return cat(cid).hypotheses[0]


def seg(i, start, end, text, speaker=None):
    return Segment(i, start, end, text, speaker=speaker)


def test_windows_group_fragments_with_neighbours():
    segs = [seg(0, 0, 2, "It is still on its own."),
            seg(1, 2, 6, "The point is that nobody in this country has ever asked the people what they want"),
            seg(2, 6, 9, "and that is why I am saying this today in front of all of you."),
            seg(3, 9, 10, "Thank you.")]
    w = fusion.build_windows(segs, min_words=25)
    assert w == [[0, 1, 2, 3]] or w[0][:2] == [0, 1]
    assert all(len(x) >= 1 for x in w) and sorted(i for x in w for i in x) == [0, 1, 2, 3]


def test_windows_never_mix_speakers_and_respect_limits():
    segs = [seg(0, 0, 2, "short one", "A"), seg(1, 2, 4, "short two", "B"), seg(2, 4, 6, "short three", "B")]
    assert fusion.build_windows(segs, min_words=25) == [[0], [1, 2]]
    long = [seg(i, i * 20, i * 20 + 19, "word " * 5) for i in range(4)]
    assert all(len(x) <= 2 for x in fusion.build_windows(long, min_words=100, max_seconds=40))


def test_calibration_removes_weak_yes():
    assert S.calibrate(0.5, "rhetoric") == 0.0
    assert S.calibrate(0.97, "rhetoric") == pytest.approx(0.94)
    assert S.calibrate(0.8, "rhetoric") < 0.8
    assert S.calibrate(0.8, "unknown-group") == 0.8


def test_quoting_lowers_scores_even_with_hateful_words():
    zs = {hyp("misogyny"): 0.95, hyp("reported_speech"): 0.95}
    text = "They teach that a woman is a sex doll."
    quoted = fusion.score_categories(text, {"identity_attack": 0.1}, zs, TAX.categories, S)
    plain = fusion.score_categories(text, {"identity_attack": 0.1}, {hyp("misogyny"): 0.95}, TAX.categories, S)
    assert quoted["misogyny"] < 0.65 * plain["misogyny"]
    hateful = fusion.score_categories(text, {"identity_attack": 0.95}, zs, TAX.categories, S)
    hateful_plain = fusion.score_categories(text, {"identity_attack": 0.95}, {hyp("misogyny"): 0.95}, TAX.categories, S)
    # quoting a hateful view uses hateful words - the discount must survive (only partly weakened)
    assert hateful["misogyny"] < 0.8 * hateful_plain["misogyny"]
    assert hateful["misogyny"] > quoted["misogyny"]
    assert quoted["reported_speech"] > 0.9 and "reported_speech" not in {c.id for c in TAX.categories if c.group in ("hate", "harm")}


def test_hate_and_counter_speech_contradiction_is_resolved():
    zs = {hyp("islamophobia"): 0.96, hyp("counter_speech"): 0.98}
    text = "You want to build an Islamic system in this country"
    calm = fusion.score_categories(text, {"identity_attack": 0.05, "hate": 0.05}, zs, TAX.categories, S)
    assert calm["islamophobia"] < S.medium < calm["counter_speech"]        # reads as criticism, not hate
    angry = fusion.score_categories(text, {"identity_attack": 0.9, "hate": 0.9}, zs, TAX.categories, S)
    assert angry["islamophobia"] > S.high and angry["counter_speech"] < S.low   # reads as hate


def test_context_flags_never_raise_risk():
    segs = []
    for i in range(3):
        to = {"sentiment": {"neutral": 1.0}, "emotions": {"neutral": 1.0}, "signals": {},
              "zero_shot": {hyp("reported_speech"): 0.99, hyp("empathy"): 0.99}}
        segs.append(fusion.build_segment({"id": i, "start": i * 5.0, "end": i * 5.0 + 4, "text": "they say so"},
                                         to, None, None, TAX.categories, S))
    rep = fusion.build_report({"duration": 15}, segs, TAX.categories, TAX.groups, S)
    assert rep["overall"]["flags"] == [] and rep["overall"]["risk_score"] == 0
    assert "quotes or describes" in rep["overall"]["summary"]


def test_evidence_shows_context_once_per_window():
    segs = []
    for i in range(3):
        to = {"sentiment": {"negative": 1.0}, "emotions": {"anger": 1.0}, "signals": {"obscene": 0.9 - i * 0.1},
              "zero_shot": {}, "window": 0, "context": "first part second part third part"}
        segs.append(fusion.build_segment({"id": i, "start": i * 5.0, "end": i * 5.0 + 4, "text": f"part {i}"},
                                         to, None, None, TAX.categories, S))
    prof = next(c for c in fusion.build_report({"duration": 15}, segs, TAX.categories, TAX.groups, S)
                ["overall"]["categories"] if c["id"] == "profanity")
    assert len(prof["evidence"]) == 1 and prof["evidence"][0]["context"] == "first part second part third part"
    assert prof["flagged_segments"] == 3
