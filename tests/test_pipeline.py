import json
import shutil
import subprocess

import pytest

from app.config import Settings, load_taxonomy
from app.pipeline import fusion
from app.pipeline.analyzer import VideoAnalyzer
from app.pipeline.transcribe import Segment, merge_short
from tests.fakes import COUNTER, HATEFUL, NEUTRAL, FakeAudio, FakeText, FakeDiarizer, FakeTranscriber, FakeVisual

TAX = load_taxonomy()


def cat(cid):
    return next(c for c in TAX.categories if c.id == cid)


def test_taxonomy_loads_and_is_large():
    assert len(TAX.categories) >= 40
    groups = {c.group for c in TAX.categories}
    assert {"hate", "harm", "rhetoric", "prosocial"} <= groups
    for cid in ("misogyny", "antisemitism", "islamophobia", "homophobia", "sectarianism"):
        assert cat(cid).corroborate and cat(cid).dampen


def test_target_matching_uses_word_boundaries():
    c = cat("misogyny")
    assert c.mentions_target("Women can't lead") is True
    assert c.mentions_target("Showmanship matters") is False   # 'man' inside a word
    assert cat("transphobia").mentions_target("the khawaja sira community") is True


def test_corroboration_and_target_penalty():
    s, c = TAX.scoring, cat("islamophobia")
    h = c.hypotheses[0]
    strong = fusion.score_category(c, "muslims are a threat", {"hate": 1.0}, {h: 0.9}, s)
    weak = fusion.score_category(c, "muslims are a threat", {"hate": 0.0}, {h: 0.9}, s)
    no_target = fusion.score_category(c, "they are a threat", {"hate": 1.0}, {h: 0.9}, s)
    z = s.calibrate(0.9, "hate")
    assert z == pytest.approx((0.9 - 0.3) / 0.7)
    assert strong == pytest.approx(z)
    assert weak == pytest.approx(z * s.zero_shot_floor)
    assert no_target == pytest.approx(z * s.target_absent_penalty)


def test_counter_speech_dampens_hate_scores():
    text = FakeText()
    texts = [HATEFUL, COUNTER]
    hyps = fusion.all_hypotheses(TAX.categories)
    zs, sig = text.zero_shot(texts, hyps), text.signals(texts)
    hate = fusion.score_categories(HATEFUL, sig[0], zs[0], TAX.categories, TAX.scoring)
    counter = fusion.score_categories(COUNTER, sig[1], zs[1], TAX.categories, TAX.scoring)
    assert hate["islamophobia"] > 0.75
    assert counter["islamophobia"] < 0.3
    assert counter["counter_speech"] > 0.6


def test_signal_and_blend_sources():
    s = TAX.scoring
    assert fusion.score_category(cat("profanity"), "x", {"obscene": 0.7}, {}, s) == pytest.approx(0.7)
    th = cat("threat")
    v = fusion.score_category(th, "x", {"threat": 1.0}, {th.hypotheses[0]: 0.0}, s)
    assert v == pytest.approx(th.signal_weight)


def test_emotion_projection_and_fusion():
    t = fusion.project_emotions({"annoyance": 0.6, "joy": 0.2}, fusion.GO_EMOTIONS_MAP)
    assert max(t, key=t.get) == "anger" and sum(t.values()) == pytest.approx(1)
    a = fusion.project_emotions({"hap": 1.0}, fusion.SER_MAP)
    fused = fusion.fuse_emotions(t, a, None, {"text": 0.5, "audio": 0.5, "face": 0.25})
    assert fused["joy"] > t["joy"]
    assert fusion.fuse_emotions(None, None, None, {}) is None


def test_tone_mismatch_detects_sarcasm_like_pattern():
    w = TAX.scoring.modality_weights
    happy_words = {"positive": 0.95, "neutral": 0.05, "negative": 0.0}
    angry_voice = {"anger": 1.0, **{e: 0.0 for e in fusion.EMOTIONS if e != "anger"}}
    assert fusion.tone_mismatch(happy_words, angry_voice, None, w) > 0.9
    assert fusion.tone_mismatch(happy_words, None, None, w) is None


def test_merge_short_segments():
    segs = [Segment(0, 0, 0.5, "Yes."), Segment(1, 0.5, 4, "I think this is a long sentence."),
            Segment(2, 4, 8, "Another full sentence here please.")]
    out = merge_short(segs)
    assert len(out) == 2 and out[0].text.startswith("Yes. I think") and [s.id for s in out] == [0, 1]


@pytest.fixture
def media(tmp_path):
    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg not installed")
    path = tmp_path / "clip.mp4"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc=size=160x120:rate=10",
                    "-f", "lavfi", "-i", "sine=frequency=220", "-t", "8", "-pix_fmt", "yuv420p",
                    "-shortest", str(path)], check=True)
    return path


def make_analyzer(text=None, **kw):
    return VideoAnalyzer(Settings(device="cpu", **kw), TAX, text=text or FakeText(), audio=FakeAudio(),
                         visual=FakeVisual(), transcriber=FakeTranscriber(), diarizer=FakeDiarizer())


def test_full_pipeline_report(media):
    stages = []
    report = make_analyzer().analyze(media, mode="thorough", progress=lambda f, s: stages.append((f, s)))
    o = report["overall"]
    json.dumps(report)  # serialisable
    assert report["meta"]["translated"] and report["meta"]["modalities"]["face"]
    assert len(report["segments"]) == 2
    assert o["risk_score"] >= 70 and o["risk_level"] in ("medium", "high")
    flagged = {f["id"] for f in o["flags"]}
    assert {"islamophobia", "dehumanization"} <= flagged
    assert "antisemitism" not in flagged
    isl = next(c for c in o["categories"] if c["id"] == "islamophobia")
    assert isl["evidence"][0]["segment_id"] == 0 and isl["flagged_segments"] == 1
    assert o["emotions"]["fused"]["anger"] > 0.3
    assert o["delivery"]["raised_voice_ratio"] > 0 and o["face"]["face_visible_ratio"] == 1.0
    assert "Islamophobia" in o["summary"]
    assert stages[-1] == (1.0, "Done") and all(a[0] <= b[0] for a, b in zip(stages, stages[1:]))


def test_fast_mode_skips_clean_segments(media):
    text = FakeText()
    report = make_analyzer(text=text).analyze(media, mode="fast")
    detailed_call = text.zero_shot_calls[1]
    assert detailed_call[0] == [HATEFUL]          # neutral segment not screened in
    assert report["segments"][1]["zero_shot_skipped"] is True
    assert {f["id"] for f in report["overall"]["flags"]} >= {"islamophobia"}


def test_text_only_and_empty_inputs():
    a = make_analyzer()
    r = a.analyze_text(f"{NEUTRAL}. {COUNTER}.")
    assert len(r["segments"]) == 2 and r["overall"]["risk_score"] < 40
    empty = fusion.build_report({"duration": 0}, [], TAX.categories, TAX.groups, TAX.scoring)
    assert empty["overall"]["risk_score"] == 0


def test_transcriber_feeds_samples_not_paths(tmp_path):
    """Whisper must get decoded samples, never a path (its PyAV decoder breaks on PyAV >= 14)."""
    import numpy as np
    import soundfile as sf
    from types import SimpleNamespace
    from app.pipeline.transcribe import Transcriber

    wav = tmp_path / "a.wav"
    sf.write(wav, np.zeros(16000, dtype=np.float32), 16000)
    seen = []

    class Model:
        def transcribe(self, audio, **kw):
            seen.append((type(audio), kw["task"]))
            seg = SimpleNamespace(start=0.0, end=1.0, text=" hola amigos que tal", words=[])
            return iter([seg]), SimpleNamespace(language="es", language_probability=0.9)

    t = Transcriber("small", "cpu")
    t._model = Model()
    out = t.transcribe(str(wav), translate=True)
    assert seen == [(np.ndarray, "transcribe"), (np.ndarray, "translate")]
    assert out["translated"] and out["language"] == "es"


def test_whisper_auto_size_and_language_choice(media):
    from app.pipeline.transcribe import resolve_model_size
    assert resolve_model_size("auto", "cuda") == "large-v3" and resolve_model_size("auto", "cpu") == "small"
    assert resolve_model_size("medium", "cuda") == "medium"
    tr = FakeTranscriber()
    a = VideoAnalyzer(Settings(device="cpu"), TAX, text=FakeText(), audio=FakeAudio(), visual=FakeVisual(),
                      transcriber=tr)
    a.analyze(media, language="ur")
    assert tr.language == "ur"
    a.analyze(media)
    assert tr.language is None


def test_api_rejects_unknown_language(tmp_path, monkeypatch, media):
    from fastapi.testclient import TestClient
    from app import config
    from app.main import create_app
    monkeypatch.setenv("VSA_DATA_DIR", str(tmp_path / "d"))
    config.get_settings.cache_clear()
    c = TestClient(create_app(lambda: None))
    with open(media, "rb") as f:
        r = c.post("/api/analyze", files={"file": ("c.mp4", f, "video/mp4")}, data={"language": "xx"})
    assert r.status_code == 400
    config.get_settings.cache_clear()
