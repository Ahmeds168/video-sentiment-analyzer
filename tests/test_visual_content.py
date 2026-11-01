import base64
import io
import shutil
import subprocess

import pytest

from app.config import Settings, load_taxonomy, load_visual_config
from app.pipeline import fusion
from app.pipeline.analyzer import VideoAnalyzer
from app.pipeline.visual_content import blurred_thumbnail, sample_times
from tests.fakes import FakeAudio, FakeDiarizer, FakeText, FakeTranscriber, FakeVisual, FakeVisualContent
from tests.test_pipeline import media  # noqa: F401

TAX = load_taxonomy()
S = TAX.scoring
VCFG = load_visual_config("config/visual_content.yaml")


def test_config_has_expected_categories():
    ids = {c["id"] for c in VCFG["categories"]}
    assert {"violence", "blood_gore", "weapons", "dead_bodies", "nudity", "self_harm_imagery",
            "explosions_fire", "accidents"} <= ids
    assert len(VCFG["neutral_prompts"]) >= 10


def test_frame_scores_sum_prompts_and_rescale():
    weapons = next(c for c in VCFG["categories"] if c["id"] == "weapons")
    probs = {weapons["prompts"][0]: 0.5, weapons["prompts"][1]: 0.2, VCFG["neutral_prompts"][0]: 0.3}
    sc = fusion.frame_category_scores(probs, VCFG)
    assert sc["weapons"] == 1.0 and sc["violence"] == 0.0
    mild = fusion.frame_category_scores({weapons["prompts"][0]: 0.3}, VCFG)
    assert 0 < mild["weapons"] < 0.5


def test_sampling_caps_frames_for_long_videos():
    t, step = sample_times(470, 2, 900)
    assert step == 2 and len(t) == 235
    t, step = sample_times(7200, 2, 900)
    assert len(t) <= 900 and step == 8


def test_intervals_evidence_and_risk():
    vis = FakeVisualContent(config=VCFG, hot={"weapons": [(10, 20)], "blood_gore": [(40, 41)]}).analyze(
        "x", 60, S.low)
    cats = {c["id"]: c for c in fusion.aggregate_visual(vis, VCFG, S)}
    w = cats["weapons"]
    assert w["severity"] == "high" and w["flagged_segments"] == 1
    assert w["intervals"][0]["start"] == 11.0 and w["intervals"][0]["end"] == 21.0
    assert len(w["evidence"]) == 1 and w["evidence"][0]["thumbnail"].startswith("data:image/jpeg")
    assert cats["violence"]["severity"] == "none" and cats["violence"]["evidence"] == []

    assert cats["blood_gore"]["severity"] == "none"          # a single-frame spike is ignored
    rep = fusion.build_report({"duration": 60}, [], TAX.categories, TAX.groups, S, visual=vis, visual_cfg=VCFG)
    o = rep["overall"]
    assert o["risk_score"] >= 75 and {f["id"] for f in o["flags"]} == {"weapons"}
    assert "1 time range" in o["summary"] or "Weapons (high) at 00:11" in o["summary"]
    assert "only the visual content was analysed" in o["summary"] and "Weapons (high) at 00:11" in o["summary"]


def test_thumbnails_are_small_and_blurred():
    from PIL import Image, ImageStat

    stripes = Image.frombytes("RGB", (640, 360), bytes(                   # sharp black/white stripes
        (0 if (i // 3 // 4) % 2 else 255) for i in range(640 * 360 * 3)))
    uri = blurred_thumbnail(stripes, width=112, radius=7)
    out = Image.open(io.BytesIO(base64.b64decode(uri.split(",", 1)[1])))
    assert out.width <= 112
    assert ImageStat.Stat(out.convert("L")).stddev[0] < 0.25 * ImageStat.Stat(stripes.convert("L")).stddev[0]


def test_speech_video_includes_visual_content(media):  # noqa: F811
    vc = FakeVisualContent(config=VCFG, hot={"violence": [(2, 8)]})
    a = VideoAnalyzer(Settings(device="cpu"), TAX, text=FakeText(), audio=FakeAudio(), visual=FakeVisual(),
                      transcriber=FakeTranscriber(), diarizer=FakeDiarizer(), visual_content=vc)
    stages = []
    r = a.analyze(media, progress=lambda f, st: stages.append(f))
    assert vc.calls == 1 and r["meta"]["modalities"]["visual_content"]
    v = next(c for c in r["overall"]["categories"] if c["id"] == "violence")
    assert v["group"] == "visual" and v["severity"] == "high"
    assert any(f["id"] == "violence" for f in r["overall"]["flags"]) and "Visual content:" in r["overall"]["summary"]
    assert all(a_ <= b_ for a_, b_ in zip(stages, stages[1:]))          # progress never goes backwards
    again = fusion.rescore_report(r, {"0": "quoted"}, TAX.categories, TAX.groups, S, visual_cfg=VCFG)
    assert any(c["id"] == "violence" for c in again["overall"]["categories"])   # corrections keep visuals


@pytest.fixture
def silent_video(tmp_path):
    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg not installed")
    path = tmp_path / "silent.mp4"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc=size=160x120:rate=10",
                    "-t", "10", "-pix_fmt", "yuv420p", "-an", str(path)], check=True)
    return path


def test_silent_video_is_checked_visually(silent_video):
    vc = FakeVisualContent(config=VCFG, hot={"nudity": [(3, 8)]})
    a = VideoAnalyzer(Settings(device="cpu"), TAX, text=FakeText(), audio=FakeAudio(), visual=FakeVisual(),
                      transcriber=FakeTranscriber(), diarizer=FakeDiarizer(), visual_content=vc)
    r = a.analyze(silent_video)
    assert r["segments"] == [] and r["meta"]["modalities"]["text"] is False
    assert r["overall"]["risk_score"] >= 75 and r["overall"]["flags"][0]["id"] == "nudity"


def test_silent_video_without_visual_check_still_errors(silent_video):
    a = VideoAnalyzer(Settings(device="cpu", enable_visual_content=False), TAX, text=FakeText(), audio=FakeAudio(),
                      visual=FakeVisual(), transcriber=FakeTranscriber(), diarizer=FakeDiarizer())
    with pytest.raises(RuntimeError, match="no audio"):
        a.analyze(silent_video)


def test_commercial_profile_keeps_visual_check():
    s = Settings(license_profile="commercial", device="cpu")
    assert s.model_names()["visual_content"] != "off"
    assert all(c["commercial"] for c in s.credits())


def test_persistence_drops_isolated_spikes_but_keeps_steady_scenes():
    frames = [{"t": float(t), "scores": {"weapons": v}} for t, v in
              enumerate([0, 0.9, 0, 0, 0.8, 0.85, 0.9, 0, 0, 0.95])]          # spikes at 1 and 9, scene 4-6
    cats = {c["id"]: c for c in fusion.aggregate_visual({"interval": 1.0, "frames": frames}, VCFG, S)}
    w = cats["weapons"]
    assert [i["start"] for i in w["intervals"]] == [4.0] and w["peak"] == pytest.approx(0.85)
    loose = dict(VCFG, min_consecutive=1, merge_gap_seconds=1)
    w1 = {c["id"]: c for c in fusion.aggregate_visual({"interval": 1.0, "frames": frames}, loose, S)}["weapons"]
    assert len(w1["intervals"]) == 3


def test_neutral_prompts_cover_common_look_alikes():
    neutral = " ".join(VCFG["neutral_prompts"])
    assert "microphone" in neutral and "mobile phone" in neutral and VCFG["interval_seconds"] == 1
