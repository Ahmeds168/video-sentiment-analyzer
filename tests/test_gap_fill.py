"""Speech the voice detector heard but Whisper skipped gets a second pass."""
from types import SimpleNamespace

import numpy as np

from app.pipeline.transcribe import Segment, Transcriber, Word


def test_uncovered_finds_skipped_speech():
    speech = [(0.0, 16.0), (16.3, 19.0)]
    covered = [(12.5, 15.9), (16.3, 18.9)]          # words only near the end of the first region
    assert Transcriber.uncovered(speech, covered, min_len=1.0) == [(0.0, 12.3)]


def test_uncovered_ignores_short_and_covered():
    assert Transcriber.uncovered([(0, 5)], [(0, 2.2), (2.5, 5)], min_len=1.0) == []
    assert Transcriber.uncovered([(0, 5)], [], min_len=1.0) == [(0, 5)]


def test_fill_gaps_adds_translated_urdu_line(monkeypatch):
    t = Transcriber(model_size="tiny")
    calls = []

    def fake_decode(chunk, task, language):
        calls.append((task, language))
        if task == "transcribe":
            return [(0.2, 1.8, "ساحل کہاں ہے", [Word(0.2, 1.8, " ساحل")])], SimpleNamespace(language="ur")
        return [(0.2, 1.8, "Where is Sahil?", [Word(0.2, 1.0, " Where"), Word(1.0, 1.8, " Sahil?")])], SimpleNamespace(language="ur")

    monkeypatch.setattr(t, "_decode", fake_decode)
    import sys, types
    vad = types.ModuleType("faster_whisper.vad")
    vad.VadOptions = lambda: None
    vad.get_speech_timestamps = lambda audio, opts: [{"start": 0, "end": 16000 * 6}]
    monkeypatch.setitem(sys.modules, "faster_whisper", types.ModuleType("faster_whisper"))
    monkeypatch.setitem(sys.modules, "faster_whisper.vad", vad)
    analysis = [Segment(0, 4.0, 6.0, "How do you determine that?", words=[Word(4.0, 6.0, " How")])]
    added = t._fill_gaps(np.zeros(16000 * 6, dtype=np.float32), analysis, None, "en", translate=True)
    assert added == 1
    assert [s.text for s in analysis] == ["Where is Sahil?", "How do you determine that?"]
    assert analysis[0].original_text == "ساحل کہاں ہے"
    assert ("transcribe", None) in calls and ("translate", "ur") in calls


def test_language_names():
    from app.pipeline.transcribe import language_name
    assert language_name("hi") == "Hindi" and language_name("UR") == "Urdu"
    assert language_name("xx") == "xx" and language_name(None) == "unknown"
