import numpy as np
import pytest

from app.config import Settings, load_taxonomy
from app.pipeline import diarize
from app.pipeline.analyzer import VideoAnalyzer
from app.pipeline.speakers import (Turn, attribute_speakers, smooth_labels, split_by_speaker,
                                   windows_to_turns)
from app.pipeline.transcribe import Segment
from tests.fakes import (COUNTER, HATEFUL, NEUTRAL, FakeAudio, FakeDiarizer, FakeText, FakeTranscriber,
                         FakeVisual, words_for)
from tests.test_pipeline import media  # noqa: F401  (fixture)

TAX = load_taxonomy()


def seg(i, start, end, text):
    return Segment(i, start, end, text, words=words_for(text, start, end))


def test_split_segment_at_speaker_change():
    s = seg(0, 0.0, 6.0, "are you sure about that answer yes I am completely sure")
    turns = [Turn(0.0, 3.3, "A"), Turn(3.3, 6.0, "B")]
    out = split_by_speaker([s], turns)
    assert [x.speaker for x in out] == ["A", "B"]
    assert out[0].text == "are you sure about that answer"
    assert out[1].text.startswith("yes I am")
    assert out[0].end <= out[1].start


def test_single_word_flicker_is_absorbed():
    s = seg(0, 0.0, 5.0, "one two three four five six seven eight nine ten")
    turns = [Turn(0, 2.0, "A"), Turn(2.0, 2.5, "B"), Turn(2.5, 5.0, "A")]   # 'five' alone -> B
    out = split_by_speaker([s], turns)
    assert len(out) == 1 and out[0].speaker == "A"


def test_segment_without_words_uses_overlap():
    s = Segment(0, 1.0, 5.0, "no word timings here at all")
    out = split_by_speaker([s], [Turn(0, 2.0, "A"), Turn(2.0, 6.0, "B")])
    assert out[0].speaker == "B"


def test_attribute_renames_and_never_merges_across_speakers():
    segs = [seg(0, 0, 0.8, "Hi."), seg(1, 0.8, 1.6, "Hello."), seg(2, 1.6, 5.0, "how are you doing today my friend")]
    turns = [Turn(0, 0.8, "7"), Turn(0.8, 5.0, "3")]
    out = attribute_speakers(segs, turns)
    assert [x.speaker for x in out] == ["Speaker 1", "Speaker 2"]
    assert out[1].text.startswith("Hello.")          # tiny 'Hello.' merged with same speaker only


def test_windows_to_turns_and_smoothing():
    assert smooth_labels([0, 0, 1, 0, 0, 1, 1, 1]) == [0, 0, 0, 0, 0, 1, 1, 1]
    wins = diarize.make_windows([(0.0, 4.0)])
    labels = [0] * (len(wins) // 2) + [1] * (len(wins) - len(wins) // 2)
    turns = windows_to_turns(wins, labels)
    assert [t.speaker for t in turns] == ["0", "1"]
    assert turns[0].end == pytest.approx(turns[1].start)
    assert turns[0].start == 0.0 and turns[-1].end == 4.0


def test_clustering_finds_two_voices():
    rng = np.random.default_rng(0)
    a, b = rng.normal(size=192), rng.normal(size=192)
    emb = np.vstack([a + 0.3 * rng.normal(size=192) for _ in range(20)] +
                    [b + 0.3 * rng.normal(size=192) for _ in range(15)])
    labels = diarize.cluster(emb, None, 8, 0.65)
    assert len(set(labels)) == 2
    assert len(set(labels[:20])) == 1 and len(set(labels[20:])) == 1
    assert len(set(diarize.cluster(emb, 3, 8, 0.65))) == 3     # fixed count respected


def test_embedding_backend_end_to_end_with_stub_encoder():
    rng = np.random.default_rng(1)
    voice = {0: rng.normal(size=192), 1: rng.normal(size=192)}
    d = diarize.Diarizer(Settings(device="cpu", diarization="embedding"), "cpu")
    # stub encoder: windows before 6 s sound like voice 0, after like voice 1
    d._encode = lambda clips, sr: np.vstack([voice[int(i >= 7)] + 0.2 * rng.normal(size=192)
                                             for i in range(len(clips))])
    segs = [seg(0, 0.0, 6.0, "a b c"), seg(1, 6.0, 12.0, "d e f")]
    turns = d.diarize(np.zeros(16000 * 12, dtype=np.float32), 16000, segs)
    assert len({t.speaker for t in turns}) == 2


def test_two_speaker_report(media):  # noqa: F811
    texts = (HATEFUL, COUNTER, NEUTRAL, "and the river is lovely in the evening when it is cool")
    a = VideoAnalyzer(Settings(device="cpu"), TAX, text=FakeText(), audio=FakeAudio(), visual=FakeVisual(),
                      transcriber=FakeTranscriber(texts), diarizer=(fd := FakeDiarizer()))
    r = a.analyze(media, num_speakers=2)
    assert fd.calls == [2]
    sp = r["overall"]["speakers"]
    assert [x["id"] for x in sp] == ["Speaker 1", "Speaker 2"]
    assert sp[0]["risk_score"] > sp[1]["risk_score"]
    assert any(f["id"] == "islamophobia" for f in sp[0]["flags"])
    assert not any(f["id"] == "islamophobia" for f in sp[1]["flags"])
    assert sum(x["share"] for x in sp) == pytest.approx(1.0, abs=0.01)
    isl = next(c for c in r["overall"]["categories"] if c["id"] == "islamophobia")
    assert isl["evidence"][0]["speaker"] == "Speaker 1"
    assert "2 speakers detected" in r["overall"]["summary"]
    assert all(s["original_text"].startswith("[ur]") for s in r["segments"])
    assert r["meta"]["speaker_separation"] != "off"


def test_diarization_failure_does_not_break_analysis(media):  # noqa: F811
    class Boom:
        def diarize(self, *a, **k):
            raise RuntimeError("no model")
    a = VideoAnalyzer(Settings(device="cpu"), TAX, text=FakeText(), audio=FakeAudio(), visual=FakeVisual(),
                      transcriber=FakeTranscriber(), diarizer=Boom())
    r = a.analyze(media)
    assert r["meta"]["speaker_separation"].startswith("failed")
    assert r["overall"]["speakers"] == [] and len(r["segments"]) == 2


def test_diarization_off(media):  # noqa: F811
    a = VideoAnalyzer(Settings(device="cpu", diarization="off"), TAX, text=FakeText(), audio=FakeAudio(),
                      visual=FakeVisual(), transcriber=FakeTranscriber(), diarizer=FakeDiarizer())
    r = a.analyze(media)
    assert r["meta"]["speaker_separation"] == "off" and "speaker" not in r["segments"][0]
