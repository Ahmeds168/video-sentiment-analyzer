import pytest

from app.config import Settings, load_taxonomy
from app.pipeline.abuse import AbuseLexicon, mask, normalize
from app.pipeline.analyzer import VideoAnalyzer
from app.pipeline.transcribe import Segment
from tests.fakes import FakeAudio, FakeDiarizer, FakeText, FakeTranscriber, FakeVisual
from tests.test_pipeline import media  # noqa: F401

L = AbuseLexicon.from_file("config/abuse_lexicon.yaml")
TAX = load_taxonomy()


@pytest.mark.parametrize("text", [
    "tu harami hai", "Haramzada", "ye kameena insan", "behenchod", "bhen chod", "kuttay ka bacha",
    "khotay da puttar", "pencho", "وہ کمینہ ہے", "یہ حرامی ہے", "بے غیرت", "کتے کا بچہ", "वो हरामी है",
])
def test_detects_gaalis_in_roman_urdu_script_and_devanagari(text):
    score, matches = L.scan(text)
    assert score >= 0.55 and matches


@pytest.mark.parametrize("text", [
    "gandi baat mat karo", "the lad went home", "bawa ji aaye", "gashti party aayi", "big sale today",
    "mujhe dil se pyar hai", "chutney achi hai", "kamal hai", "dalliance", "the bench of the court",
    "گشتی پارٹی آئی", "مجھے پیسے دلا دو", "Islamophobia is wrong",
])
def test_ignores_look_alike_innocent_words(text):
    assert L.scan(text)[0] == 0.0


def test_ambiguous_animal_words_stay_below_flag():
    assert 0 < L.scan("woh kutta bhaag gaya")[0] < 0.55


def test_masks_terms_and_normalises_urdu_letter_forms():
    assert mask("harami") == "h****i" and mask("ab") == "a*"
    assert normalize("حرامي") == normalize("حرامی")          # Arabic vs Persian yeh
    score, m = L.scan("حرامي")
    assert score > 0.55 and "*" in m[0]["term"]


def test_gaali_lost_in_translation_is_still_flagged(media):  # noqa: F811
    class Tr(FakeTranscriber):
        def transcribe(self, wav, translate=True, progress=None, language=None):
            r = super().transcribe(wav, translate, progress, language)
            r["original_segments"][0].text = "تم سب حرامی ہو اور کمینے بھی"   # what was actually said
            r["segments"][0].text = "you are all bad people and also mean"    # softened translation
            return r

    a = VideoAnalyzer(Settings(device="cpu"), TAX, text=FakeText(), audio=FakeAudio(), visual=FakeVisual(),
                      transcriber=Tr(), diarizer=FakeDiarizer())
    r = a.analyze(media)
    cat = next(c for c in r["overall"]["categories"] if c["id"] == "native_abuse")
    assert cat["peak"] >= 0.75 and cat["severity"] in ("medium", "high")
    seg0 = r["segments"][0]
    assert seg0["abuse_terms"] and all("*" in t["term"] for t in seg0["abuse_terms"])
    assert cat["evidence"][0]["abuse_terms"] and "original_text" in cat["evidence"][0]
    assert any(f["id"] == "native_abuse" for f in r["overall"]["flags"])


def test_can_be_switched_off(media):  # noqa: F811
    a = VideoAnalyzer(Settings(device="cpu", enable_native_abuse=False), TAX, text=FakeText(), audio=FakeAudio(),
                      visual=FakeVisual(), transcriber=FakeTranscriber(), diarizer=FakeDiarizer())
    r = a.analyze(media)
    assert "abuse_native" not in r["segments"][0]["signals"]
