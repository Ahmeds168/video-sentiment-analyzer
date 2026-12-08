import base64
import io
import shutil
import subprocess

import pytest

from app.config import Settings, load_taxonomy, load_visual_config
from app.pipeline import fusion
from app.pipeline.analyzer import VideoAnalyzer
from app.pipeline.visual_content import VisualContentAnalyzer as RealVisualContent, blurred_thumbnail, sample_times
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


def test_nudity_needs_the_second_model_to_agree():
    from app.pipeline.visual_content import verified_score
    rule = VCFG["categories"][[c["id"] for c in VCFG["categories"]].index("nudity")]["verify"]
    assert verified_score(1.0, 0.05, rule) == 0.0        # CLIP sure, nudity model says normal -> dropped
    assert verified_score(1.0, 0.95, rule) == 1.0        # both agree -> kept
    assert verified_score(0.3, 0.95, rule) == 0.3        # never raises CLIP's own score
    assert 0.4 < verified_score(1.0, 0.65, rule) < 0.6

    vc = RealVisualContent(Settings(device="cpu"), "cpu", VCFG)
    seen = []
    vc._nsfw_probs = lambda imgs: seen.append(len(imgs)) or [0.02, 0.97][:len(imgs)]
    scores = [{"nudity": 1.0, "weapons": 0.0}, {"nudity": 0.9, "weapons": 0.0}, {"nudity": 0.0, "weapons": 0.8}]
    vc._verify(["a", "b", "c"], scores)
    assert seen == [2]                                   # only frames CLIP flagged for nudity are re-checked
    assert scores[0]["nudity"] == 0.0 and scores[1]["nudity"] == 0.9 and scores[2]["weapons"] == 0.8


def test_nudity_check_can_be_turned_off():
    s = Settings(device="cpu"); s.nsfw_model = "off"
    vc = RealVisualContent(s, "cpu", VCFG)
    vc._nsfw_probs = lambda imgs: (_ for _ in ()).throw(AssertionError("should not run"))
    scores = [{"nudity": 1.0}]
    vc._verify(["a"], scores)
    assert scores[0]["nudity"] == 1.0
    assert "Falconsai/nsfw_image_detection" in Settings(device="cpu").model_names().values()


def test_reviewer_can_dismiss_and_restore_a_visual_flag():
    vis = FakeVisualContent(config=VCFG, hot={"nudity": [(10, 20)], "weapons": [(30, 40)]}).analyze("x", 60, S.low)
    rep = fusion.build_report({"duration": 60}, [], TAX.categories, TAX.groups, S, visual=vis, visual_cfg=VCFG)
    assert {f["id"] for f in rep["overall"]["flags"]} == {"nudity", "weapons"}

    fixed = fusion.rescore_report(rep, {"visual:nudity": "dismissed"}, TAX.categories, TAX.groups, S, visual_cfg=VCFG)
    cats = {c["id"]: c for c in fixed["overall"]["categories"]}
    assert cats["nudity"]["dismissed"] and cats["nudity"]["peak"] == 0 and cats["nudity"]["evidence"] == []
    assert {f["id"] for f in fixed["overall"]["flags"]} == {"weapons"}
    assert "Nudity" not in fixed["overall"]["summary"]
    assert fixed["visual"]["dismissed"] == ["nudity"]

    # the dismissal survives a later, unrelated re-score, and can be undone
    again = fusion.rescore_report(fixed, {}, TAX.categories, TAX.groups, S, visual_cfg=VCFG)
    assert {f["id"] for f in again["overall"]["flags"]} == {"weapons"}
    back = fusion.rescore_report(again, {"visual:nudity": "auto"}, TAX.categories, TAX.groups, S, visual_cfg=VCFG)
    assert {f["id"] for f in back["overall"]["flags"]} == {"nudity", "weapons"}

    with pytest.raises(ValueError):
        fusion.rescore_report(rep, {"visual:nope": "dismissed"}, TAX.categories, TAX.groups, S, visual_cfg=VCFG)
    with pytest.raises(ValueError):
        fusion.rescore_report(rep, {"visual:nudity": "maybe"}, TAX.categories, TAX.groups, S, visual_cfg=VCFG)


def test_persistence_runs_of_k_frames():
    from app.pipeline.fusion import _persistent
    raw = [(0, 0.0), (1, 0.9), (2, 0.9), (3, 0.9), (4, 0.0), (5, 0.8), (6, 0.8), (7, 0.8), (8, 0.8), (9, 0.1)]
    two = dict(_persistent(raw, 2, 1.0))
    assert two[1] == 0.9 and two[0] == 0.0                      # k=2: same as before
    four = dict(_persistent(raw, 4, 1.0))
    assert four[1] == 0.0 and four[3] == 0.0                     # a 3-frame burst no longer counts
    assert four[5] == 0.8 and four[8] == 0.8 and four[9] == 0.1  # a 4-frame run does
    gap = [(0, 0.9), (1, 0.9), (5, 0.9), (6, 0.9)]
    assert all(v == 0.0 for _, v in _persistent(gap, 4, 1.0))   # a sampling gap breaks the run


def test_self_harm_needs_four_frames():
    import yaml
    cfg = yaml.safe_load(open("config/visual_content.yaml"))
    sh = next(c for c in cfg["categories"] if c["id"] == "self_harm_imagery")
    assert sh["min_consecutive"] == 4
    assert any("milkshake" in p for p in cfg["neutral_prompts"])


class FakeShield:
    """Stands in for ShieldGemma: says 'yes' only for frames whose image is marked bad."""
    def __init__(self):
        self.calls = []

    def check(self, image, policies):
        self.calls.append((image, tuple(policies)))
        return {p: (0.95 if image == "bad" else 0.05) for p in policies}


def test_safety_model_must_agree():
    from app.pipeline.visual_content import apply_safety
    frames = [{"t": 0, "scores": {"self_harm_imagery": 0.9, "violence": 0.0}},
              {"t": 1, "scores": {"self_harm_imagery": 0.8, "violence": 0.6}},
              {"t": 2, "scores": {"self_harm_imagery": 0.0, "violence": 0.0}}]
    images = {0: "banana shake", 1: "bad"}
    checks = {"self_harm_imagery": {"policy": "self_harm"}, "violence": {"policy": "violence"}}
    shield = FakeShield()
    n = apply_safety(frames, images, checks, shield, {"floor": 0.25, "full_at": 0.75})
    assert n == 2
    assert frames[0]["scores"]["self_harm_imagery"] == 0.0          # CLIP said yes, ShieldGemma said no
    assert frames[1]["scores"]["self_harm_imagery"] == 0.8          # both agree: CLIP's score kept
    assert frames[1]["scores"]["violence"] == 0.6
    assert ("bad", ("self_harm", "violence")) in shield.calls       # one call per frame, both policies


def test_safety_limit_drops_unchecked_flags():
    from app.pipeline.visual_content import apply_safety
    frames = [{"t": i, "scores": {"nudity": 0.5 + i / 10}} for i in range(3)]
    shield = FakeShield()
    apply_safety(frames, {0: "bad", 1: "bad", 2: "bad"}, {"nudity": {"policy": "sexual"}}, shield,
                 {"floor": 0.25, "full_at": 0.75}, max_frames=2)
    assert [f["scores"]["nudity"] for f in frames] == [0.0, 0.6, 0.7]   # the weakest, unchecked frame is cleared


def test_safety_config_covers_the_hard_categories():
    import yaml
    cfg = yaml.safe_load(open("config/visual_content.yaml"))
    pol = {c["id"]: c.get("safety_check", {}).get("policy") for c in cfg["categories"]}
    assert pol["nudity"] == "sexual" and pol["self_harm_imagery"] == "self_harm"
    assert pol["violence"] == "violence" and pol["blood_gore"] == "violence"
    assert "self_harm" in cfg["safety"]["custom_policies"]
