"""Second check by a language model (verify.py), reviewer flag labels and the label export."""
import json

from app.config import Settings, load_taxonomy
from app.pipeline import fusion, verify
from app.pipeline.analyzer import VideoAnalyzer
from tests.fakes import COUNTER, HATEFUL, NEUTRAL, FakeAudio, FakeText, FakeVisual

TAX = load_taxonomy()
S = TAX.scoring


class FakeVerifier:
    model_name = "fake-reviewer"

    def __init__(self, keep=False, view="quoted"):
        self.keep, self.view, self.calls = keep, view, []

    def review(self, messages, category_ids):
        self.calls.append((messages, category_ids))
        return {"speaker_view": self.view,
                "verdicts": {c: {"keep": self.keep, "reason": "describes someone else's view"} for c in category_ids}}


def analyzer(verifier=None, **kw):
    return VideoAnalyzer(Settings(device="cpu", **kw), TAX, text=FakeText(), audio=FakeAudio(), visual=FakeVisual(),
                         verifier=verifier)


def cat(report, cid):
    return next(c for c in report["overall"]["categories"] if c["id"] == cid)


def test_parse_reads_json_even_with_extra_text():
    raw = 'Sure!\n```json\n{"speaker_view": "quoted", "verdicts": {"conspiracy": {"keep": false, "reason": "reports a view"}, "x": {"keep": true}}}\n```'
    out = verify.parse_response(raw, ["conspiracy"])
    assert out == {"speaker_view": "quoted", "verdicts": {"conspiracy": {"keep": False, "reason": "reports a view"}}}
    assert verify.parse_response('{"verdicts": {"conspiracy": {"keep": "no"}}}', ["conspiracy"])["verdicts"]["conspiracy"]["keep"] is False
    assert verify.parse_response("I cannot help", ["conspiracy"]) is None
    assert verify.parse_response('{"speaker_view": "own", "verdicts": {}}', ["conspiracy"]) is None


def test_prompt_shows_original_text_context_and_categories():
    msgs = verify.build_prompt([{"text": "The view given is that...", "original_text": "انہوں نے ویو دیا", "speaker": "Speaker 1"}],
                               [{"text": "before"}], [], [{"id": "conspiracy", "label": "Conspiracy theory", "description": "secret group"}])
    user = msgs[1]["content"]
    assert "انہوں نے ویو دیا" in user and "before" in user and '"conspiracy"' in user and "Speaker 1" in user
    assert "not holding it" in msgs[0]["content"]


def test_no_second_check_on_cpu_by_default():
    a = analyzer()
    assert a.s.enable_verify is False
    assert a.s.model_names()["flag_check"] == "off"


def test_rejected_flags_drop_and_keep_the_reason():
    before = analyzer().analyze_text(f"{HATEFUL}. {NEUTRAL}.")
    flagged = [c["id"] for c in before["overall"]["categories"]
               if c["flagged_segments"] and c["group"] not in S.non_flag_groups]
    assert flagged, "the fake hateful sentence should raise flags"
    v = FakeVerifier(keep=False)
    after = analyzer(v).analyze_text(f"{HATEFUL}. {NEUTRAL}.")
    assert v.calls and after["meta"]["second_check"]["model"]
    for cid in flagged:
        assert cat(after, cid)["peak"] < cat(before, cid)["peak"]
        cleared = cat(after, cid)["review_cleared"]
        assert cleared and cleared[0]["reason"] == "describes someone else's view"
    seg = next(x for x in after["segments"] if "terrorists" in x["text"])
    assert seg["attribution"] in ("quoted", "possibly_quoted")     # the model read it as reported speech


def test_confirmed_flags_stay():
    before = analyzer().analyze_text(f"{HATEFUL}. {NEUTRAL}.")
    after = analyzer(FakeVerifier(keep=True, view="own")).analyze_text(f"{HATEFUL}. {NEUTRAL}.")
    cid = next(c["id"] for c in before["overall"]["categories"] if c["flagged_segments"] and c["group"] == "hate")
    assert cat(after, cid)["peak"] == cat(before, cid)["peak"]
    assert cat(after, cid)["evidence"][0]["review"]["keep"] is True


def test_reviewer_labels_beat_the_model_and_survive_rescoring():
    rep = analyzer(FakeVerifier(keep=False)).analyze_text(f"{HATEFUL}. {NEUTRAL}.")
    cid = next(c["id"] for c in rep["overall"]["categories"] if c["review_cleared"] and c["group"] == "hate")
    assert rep and cat(rep, cid)["review_cleared"]
    seg = next(s for s in rep["segments"] if "terrorists" in s["text"])
    low = seg["categories"][cid]
    marked = fusion.rescore_report(rep, {f"label:{seg['id']}:{cid}": "correct"}, TAX.categories, TAX.groups, S)
    s2 = next(s for s in marked["segments"] if s["id"] == seg["id"])
    assert s2["labels"] == {cid: "correct"} and s2["categories"][cid] > low and s2["review"]
    false = fusion.rescore_report(marked, {f"label:{seg['id']}:{cid}": "false"}, TAX.categories, TAX.groups, S)
    s3 = next(s for s in false["segments"] if s["id"] == seg["id"])
    assert s3["categories"][cid] < S.low and cat(false, cid)["false_labelled"][0]["segment_id"] == seg["id"]
    assert all(x["segment_id"] != seg["id"] for x in cat(false, cid)["review_cleared"])   # labelled moments leave the list
    undone = fusion.rescore_report(false, {f"label:{seg['id']}:{cid}": "auto"}, TAX.categories, TAX.groups, S)
    assert "labels" not in next(s for s in undone["segments"] if s["id"] == seg["id"])


def test_bad_label_override_is_refused():
    rep = analyzer().analyze_text(f"{HATEFUL}.")
    import pytest
    with pytest.raises(ValueError):
        fusion.rescore_report(rep, {"label:0:not_a_category": "false"}, TAX.categories, TAX.groups, S)
    with pytest.raises(ValueError):
        fusion.rescore_report(rep, {"label:0:islamophobia": "maybe"}, TAX.categories, TAX.groups, S)


def test_only_concern_categories_are_sent_for_checking():
    rep = analyzer().analyze_text(f"{HATEFUL}. {COUNTER}. {NEUTRAL}.")
    groups = {c.id: c.group for c in TAX.categories}
    for cand in fusion.verify_candidates(rep["segments"], TAX.categories, S):
        assert all(groups[c] not in S.non_flag_groups and groups[c] != "visual" for c in cand["categories"])


def test_label_export_and_evaluation(tmp_path, monkeypatch, capsys):
    from fastapi.testclient import TestClient
    from app import config
    from app.main import create_app

    monkeypatch.setenv("VSA_DATA_DIR", str(tmp_path / "data"))
    config.get_settings.cache_clear()
    client = TestClient(create_app(lambda: analyzer()))
    rep = analyzer(FakeVerifier(keep=False)).analyze_text(f"{HATEFUL}. {NEUTRAL}.")
    cid = next(c["id"] for c in rep["overall"]["categories"] if c["review_cleared"] and c["group"] == "hate")
    seg = next(s for s in rep["segments"] if "terrorists" in s["text"])
    rep = fusion.rescore_report(rep, {f"label:{seg['id']}:{cid}": "correct"}, TAX.categories, TAX.groups, S)
    results = config.get_settings().results_dir
    results.mkdir(parents=True, exist_ok=True)
    (results / "job1.json").write_text(json.dumps(rep), encoding="utf-8")

    r = client.get("/api/labels/export")
    assert r.status_code == 200 and "attachment" in r.headers["content-disposition"]
    rows = [json.loads(x) for x in r.text.splitlines()]
    row = next(x for x in rows if x["segment_id"] == seg["id"] and x["category"] == cid)
    assert row["label"] == "correct" and row["second_check_keep"] is False and row["first_stage_score"] >= 0.55
    assert row["final_score"] >= 0.55                    # the human label overruled the model

    path = tmp_path / "labels.jsonl"
    path.write_text(r.text, encoding="utf-8")
    import runpy, sys
    monkeypatch.setattr(sys, "argv", ["evaluate.py", str(path)])
    runpy.run_path("scripts/evaluate.py", run_name="__main__")
    out = capsys.readouterr().out
    assert "All categories" in out and "100%" in out      # one correct first-stage flag
    config.get_settings.cache_clear()
