import json
import time

import pytest
from fastapi.testclient import TestClient

from app.config import Settings, load_taxonomy
from app.main import create_app
from app.pipeline import fusion
from app.pipeline.analyzer import VideoAnalyzer
from tests.fakes import FakeAudio, FakeDiarizer, FakeText, FakeTranscriber, FakeVisual
from tests.test_pipeline import media  # noqa: F401  (fixture)

TAX = load_taxonomy()
S = TAX.scoring
H = {c.id: c.hypotheses[0] for c in TAX.categories if c.hypotheses}


def make_report(quote_score):
    """Two sentences: a misogynistic line (possibly quoted) and a neutral one."""
    lines = [("And look at the matter of a woman. A woman is a sex doll.",
              {H["misogyny"]: 0.95, H["reported_speech"]: quote_score}, {"identity_attack": 0.7, "obscene": 0.6}),
             ("Today I want to talk about our economy and schools.", {}, {"identity_attack": 0.01})]
    segs = []
    for i, (text, zs, sig) in enumerate(lines):
        to = {"sentiment": {"negative": 0.8, "neutral": 0.2}, "emotions": {"disgust": 0.6, "neutral": 0.4},
              "signals": sig, "zero_shot": zs}
        segs.append(fusion.build_segment({"id": i, "start": i * 5.0, "end": i * 5.0 + 4, "text": text,
                                          "speaker": "Speaker 1"}, to, None, None, TAX.categories, S))
    return fusion.build_report({"duration": 10, "job_id": None}, segs, TAX.categories, TAX.groups, S)


def cat(report, cid):
    return next(c for c in report["overall"]["categories"] if c["id"] == cid)


def test_attribution_is_recorded_on_segments_and_evidence():
    r = make_report(quote_score=0.95)
    assert r["segments"][0]["attribution"] == "quoted" and r["segments"][0]["attribution_source"] == "auto"
    assert r["segments"][1]["attribution"] == "own"
    # a borderline quote reading with no quoting words is treated as the speaker's own view
    assert make_report(0.62)["segments"][0]["attribution"] == "own"
    ev = cat(r, "misogyny")["evidence"][0]
    assert ev["attribution"] == "quoted" and ev["speaker"] == "Speaker 1"


def test_summary_says_flagged_moment_is_a_quote():
    # quoted but language still strong enough to flag: the record must say it's a quote
    r = make_report(quote_score=0.95)
    att = r["overall"]["attribution"]
    if att["flagged_moments"]:
        assert att["quoted"] == att["flagged_moments"]
        assert "not necessarily the speaker's own opinions" in r["overall"]["summary"]
    own = make_report(quote_score=0.0)
    assert cat(own, "misogyny")["peak"] > cat(r, "misogyny")["peak"]


def test_reviewer_can_mark_quote_and_undo():
    auto = make_report(quote_score=0.0)                   # model missed the quote
    assert auto["segments"][0]["attribution"] == "own"
    base = cat(auto, "misogyny")["peak"]

    marked = fusion.rescore_report(auto, {"0": "quoted"}, TAX.categories, TAX.groups, S)
    s0 = marked["segments"][0]
    assert s0["attribution"] == "quoted" and s0["attribution_source"] == "reviewer"
    assert cat(marked, "misogyny")["peak"] < base
    assert "set by a reviewer" in marked["overall"]["summary"]
    assert marked["segments"][1] == {**auto["segments"][1]}                    # other sentence untouched

    again = fusion.rescore_report(marked, {}, TAX.categories, TAX.groups, S)   # reviewer choice persists
    assert again["segments"][0]["attribution_source"] == "reviewer"
    undone = fusion.rescore_report(marked, {"0": "auto"}, TAX.categories, TAX.groups, S)
    assert cat(undone, "misogyny")["peak"] == pytest.approx(base)
    assert undone["segments"][0]["attribution_source"] == "auto"


def test_rescore_rejects_bad_input():
    r = make_report(0.0)
    with pytest.raises(ValueError):
        fusion.rescore_report(r, {"0": "maybe"}, TAX.categories, TAX.groups, S)
    old = json.loads(json.dumps(r))
    for seg in old["segments"]:
        del seg["zero_shot"]
    with pytest.raises(ValueError, match="older version"):
        fusion.rescore_report(old, {"0": "quoted"}, TAX.categories, TAX.groups, S)


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("VSA_DATA_DIR", str(tmp_path / "data"))
    from app import config
    config.get_settings.cache_clear()
    factory = lambda: VideoAnalyzer(Settings(device="cpu"), TAX, text=FakeText(), audio=FakeAudio(),
                                    visual=FakeVisual(), transcriber=FakeTranscriber(), diarizer=FakeDiarizer())
    yield TestClient(create_app(factory))
    config.get_settings.cache_clear()


def test_rescore_endpoint_updates_saved_job(client, media):  # noqa: F811
    with open(media, "rb") as f:
        job_id = client.post("/api/analyze", files={"file": ("c.mp4", f, "video/mp4")}).json()["job_id"]
    for _ in range(100):
        j = client.get(f"/api/jobs/{job_id}").json()
        if j["status"] in ("done", "error"):
            break
        time.sleep(0.1)
    rep = j["result"]
    r = client.post("/api/rescore", json={"report": rep, "overrides": {"0": "quoted"}})
    assert r.status_code == 200 and r.json()["segments"][0]["attribution_source"] == "reviewer"
    saved = client.get(f"/api/jobs/{job_id}").json()["result"]
    assert saved["segments"][0]["attribution"] == "quoted"
    assert client.post("/api/rescore", json={"report": rep, "overrides": {"0": "nope"}}).status_code == 400


def test_job_ids_cannot_escape_results_folder(client):
    assert client.app.state.jobs.get("../../etc/passwd") is None
    rep = make_report(0.0)
    rep["meta"]["job_id"] = "../../secret"
    assert client.post("/api/rescore", json={"report": rep, "overrides": {}}).status_code == 200


def test_quotes_count_less_in_risk_score_but_stay_visible():
    own, quoted = make_report(0.0), make_report(0.95)
    assert quoted["overall"]["risk_score"] < own["overall"]["risk_score"]
    assert cat(quoted, "identity_attack")["peak"] == cat(own, "identity_attack")["peak"]   # words still shown


def _att(text, zs, original=None):
    to = {"sentiment": {"neutral": 1.0}, "emotions": {"neutral": 1.0}, "signals": {}, "zero_shot": zs}
    seg = {"id": 0, "start": 0, "end": 3, "text": text, **({"original_text": original} if original else {})}
    return fusion.build_segment(seg, to, None, None, TAX.categories, S)


OWN = next(c for c in TAX.categories if c.id == "reported_speech").opposite[0]


def test_prediction_is_not_a_quote():
    # the real case: the quote model said 0.79 for a plain prediction
    seg = _att("money wont matter in 2030", {H["reported_speech"]: 0.79, OWN: 0.9})
    assert seg["attribution"] == "own" and seg["categories"]["reported_speech"] < S.low
    # even with the own-view reading missing (older reports), it is no more than "possibly"
    old = _att("money wont matter in 2030", {H["reported_speech"]: 0.79})
    assert old["attribution"] in ("own", "possibly_quoted")


@pytest.mark.parametrize("text,original", [
    ("They say money won't matter in 2030.", None),
    ("According to him, money won't matter in 2030.", None),
    ("Some people think money won't matter in 2030.", None),
    ('He said "money won\'t matter in 2030".', None),
    ("Money won't matter in 2030.", "log kehte hain 2030 mein paisa koi maine nahi rakhega"),
    ("Money won't matter in 2030.", "لوگ کہتے ہیں کہ 2030 میں پیسہ اہم نہیں ہوگا"),
])
def test_quoting_words_keep_the_quote_reading(text, original):
    seg = _att(text, {H["reported_speech"]: 0.95, OWN: 0.9}, original)
    assert seg["attribution"] == "quoted"


def test_quote_cue_words():
    assert fusion.has_quote_cue("they teach that a woman is a sex doll")
    assert not fusion.has_quote_cue("money wont matter in 2030")
    assert not fusion.has_quote_cue("I think money won't matter")         # own opinion, not a quote


# Real false flag (Nov 2026): a speaker describing an anti-establishment view was scored 0.99 conspiracy.
ESTAB_EN = ("The view given is that from 1947 onwards, whatever the Prime Minister is in Pakistan, he is caught and "
            "thrown into jail and then he is made a part of the government, and they are making us fall.")
ESTAB_UR = "تیسرا انہوں نے ایک انٹی اسٹیبلشمنٹ ایک ویو دیا ہے وہ ویو یہ دیا ہے کہ انیس سو سنتالیس سے لے کے آپ پاکستان کو دیکھ لیں"


@pytest.mark.parametrize("text", [
    ESTAB_EN, ESTAB_UR, "They gave an anti-establishment view of history.", "Their argument is that the army runs everything.",
    "the narrative being pushed is that elections are fixed", "un ka mauqif yeh hai ke", "ان کا بیانیہ یہ ہے کہ",
])
def test_describing_a_view_is_a_quote_cue(text):
    assert fusion.has_quote_cue(text)


@pytest.mark.parametrize("text", ["I think the view from the top is great", "This is my view.", "nazriya pakistan"])
def test_own_view_words_are_not_quote_cues(text):
    assert not fusion.has_quote_cue(text)


def test_open_criticism_is_not_a_conspiracy_theory():
    con = next(c for c in TAX.categories if c.id == "conspiracy")
    assert con.opposite and con.opposite[0] in fusion.all_hypotheses(TAX.categories)
    secret = fusion.score_categories("They are secretly controlling everything.", {}, {con.hypotheses[0]: 0.99, con.opposite[0]: 0.05},
                                     TAX.categories, S)
    open_ = fusion.score_categories(ESTAB_EN, {}, {con.hypotheses[0]: 0.99, con.opposite[0]: 0.95}, TAX.categories, S)
    assert secret["conspiracy"] >= 0.7
    assert open_["conspiracy"] < 0.35       # below the flag threshold: open criticism plus a described view


def test_old_reports_keep_their_conspiracy_score_when_rescored():
    old = {"This text promotes a conspiracy theory.": 0.9}
    con = next(c for c in TAX.categories if c.id == "conspiracy")
    assert fusion._with_renamed(old)[con.hypotheses[0]] == 0.9


def test_explicit_view_description_is_at_least_possibly_a_quote():
    rs = next(c for c in TAX.categories if c.id == "reported_speech")
    zs = {rs.hypotheses[0]: 0.17, rs.opposite[0]: 0.97}        # the model reads the translation as opinion
    assert fusion.quote_strength(ESTAB_EN, ESTAB_EN, ESTAB_UR) == 2
    assert fusion.quote_strength("they said we would get jobs", "they said we would get jobs") == 1
    strong = fusion.score_categories(ESTAB_EN, {}, zs, TAX.categories, S, quote_cue=2)
    weak = fusion.score_categories(ESTAB_EN, {}, zs, TAX.categories, S, quote_cue=1)
    assert fusion.attribution_of(strong["reported_speech"], S) == "possibly_quoted"
    assert fusion.attribution_of(weak["reported_speech"], S) == "own"


def test_political_analysis_is_not_manipulation():
    man = next(c for c in TAX.categories if c.id == "manipulation")
    assert man.opposite and man.opposite[0] in fusion.all_hypotheses(TAX.categories)
    deal = "So Asif Ali Zardari will make a deal and if the establishment agrees, these cities will be built."
    guilt = "After everything I did for you, you still doubt me? You're imagining things."
    analysis = fusion.score_categories(deal, {}, {man.hypotheses[0]: 0.95, man.opposite[0]: 0.97}, TAX.categories, S)
    real = fusion.score_categories(guilt, {}, {man.hypotheses[0]: 0.95, man.opposite[0]: 0.02}, TAX.categories, S)
    assert analysis["manipulation"] < 0.35 and real["manipulation"] >= 0.7
    old = {"This text tries to manipulate, guilt-trip or gaslight the listener.": 0.8}
    assert fusion._with_renamed(old)[man.hypotheses[0]] == 0.8
