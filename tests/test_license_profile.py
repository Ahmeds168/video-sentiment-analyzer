import numpy as np
import pytest

from app.config import COMMERCIAL_ZERO_SHOT, Settings, load_taxonomy
from app.pipeline import fusion
from app.pipeline.analyzer import VideoAnalyzer
from app.pipeline.audio_models import AudioAnalyzer
from app.pipeline.text_models import TextAnalyzer
from app.pipeline.transcribe import Segment
from tests.fakes import FakeAudio, FakeDiarizer, FakeText, FakeTranscriber, FakeVisual
from tests.test_pipeline import media  # noqa: F401  (fixture)

TAX = load_taxonomy()


def test_commercial_profile_defaults(monkeypatch):
    for k in ("VSA_ENABLE_VISUAL", "VSA_ENABLE_VOICE_EMOTION", "VSA_ENABLE_HATE_MODEL",
              "VSA_ENABLE_IRONY_MODEL", "VSA_ZERO_SHOT_MODEL"):
        monkeypatch.delenv(k, raising=False)
    s = Settings(license_profile="commercial")
    assert s.zero_shot_model == COMMERCIAL_ZERO_SHOT
    assert not (s.enable_visual or s.enable_voice_emotion or s.enable_hate_model or s.enable_irony_model)
    assert all(c["commercial"] for c in s.credits())
    assert any("Cardiff NLP" in c.get("attribution", "") for c in s.credits())
    r = Settings(license_profile="research")
    assert r.enable_visual and r.enable_hate_model and r.zero_shot_model != COMMERCIAL_ZERO_SHOT
    assert any(not c["commercial"] for c in r.credits())


def test_explicit_settings_win_over_profile():
    s = Settings(license_profile="commercial", enable_visual=True, zero_shot_model="my/model")
    assert s.enable_visual is True and s.zero_shot_model == "my/model"
    with pytest.raises(ValueError):
        Settings(license_profile="cheap")


def test_disabled_models_are_never_loaded():
    s = Settings(license_profile="commercial", device="cpu")
    t = TextAnalyzer(s, "cpu")

    class Detox:
        def predict(self, texts):
            return {"toxicity": [0.1] * len(texts), "insult": [0.0] * len(texts)}

    t._detox = Detox()
    t._classify = lambda *a, **k: pytest.fail("hate/irony model must not run in commercial mode")
    out = t.signals(["hello there", "second"])
    assert "hate" not in out[0] and "irony" not in out[0] and out[1]["toxicity"] == 0.1

    a = AudioAnalyzer(s, "cpu")
    type(a).ser = property(lambda self: pytest.fail("voice-emotion model must not load"))
    try:
        res = a.analyze(np.random.default_rng(0).normal(size=16000 * 3).astype(np.float32) * 0.1, 16000,
                        [Segment(0, 0.0, 3.0, "a few words here")])
    finally:
        del type(a).ser
    assert res[0]["emotion"] is None and res[0]["prosody"]["words"] == 4


def test_blend_falls_back_to_zero_shot_when_signal_missing():
    sarcasm = next(c for c in TAX.categories if c.id == "sarcasm")
    zs = {sarcasm.hypotheses[0]: 0.8}
    z = TAX.scoring.calibrate(0.8, "rhetoric")          # 0.6
    assert fusion.score_category(sarcasm, "x", {}, zs, TAX.scoring) == pytest.approx(z)
    assert fusion.score_category(sarcasm, "x", {"irony": 0.0}, zs, TAX.scoring) == pytest.approx(0.5 * z)


def test_commercial_report_has_credits_and_no_face(media):  # noqa: F811
    s = Settings(license_profile="commercial", device="cpu")
    a = VideoAnalyzer(s, TAX, text=FakeText(), audio=FakeAudio(), visual=FakeVisual(),
                      transcriber=FakeTranscriber(), diarizer=FakeDiarizer())
    r = a.analyze(media)
    assert r["meta"]["license_profile"] == "commercial"
    assert r["meta"]["modalities"]["face"] is False and r["overall"]["face"] is None
    assert r["meta"]["models"]["emotion_face"] == "off" and r["meta"]["models"]["hate_speech"] == "off"
    assert r["meta"]["credits"] and all(c["commercial"] for c in r["meta"]["credits"])
