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


def test_presets_and_licences():
    from app.config import MODEL_LICENSES
    for repo in verify.PRESETS.values():
        assert MODEL_LICENSES[repo]["commercial"] is True
    assert verify.resolve_model("Qwen3.5-9B") == "Qwen/Qwen3.5-9B"
    assert verify.resolve_model("org/custom") == "org/custom"
    s = Settings(device="cpu", enable_verify=True, verify_model="gemma4-e4b")
    assert s.model_names()["flag_check"] == "google/gemma-4-E4B-it"
    assert any(c["model"] == "google/gemma-4-E4B-it" and c["commercial"] for c in s.credits())


def test_thinking_blocks_are_ignored():
    raw = '<think>The speaker says "they claim"...</think>{"speaker_view": "quoted", "verdicts": {"conspiracy": {"keep": false, "reason": "r"}}}'
    assert verify.parse_response(raw, ["conspiracy"])["speaker_view"] == "quoted"


def test_worker_process_protocol(tmp_path, monkeypatch):
    """The app talks to a separate Python over stdin/stdout; the worker keeps serving after an error."""
    import io
    import sys
    from app.pipeline import verify_worker

    class Fake:
        def __init__(self, name, device): pass
        def generate(self, messages, n):
            if messages == "boom":
                raise ValueError("bad input")
            return '{"speaker_view": "own", "verdicts": {"x": {"keep": true, "reason": "ok"}}}'
    monkeypatch.setattr(verify, "LocalModel", Fake)
    stdin = io.StringIO(json.dumps({"messages": "boom"}) + "\n" + json.dumps({"messages": [{"role": "user", "content": "hi"}]}) + "\n")
    stdout = io.StringIO()
    monkeypatch.setattr(sys, "stdin", stdin)
    monkeypatch.setattr(sys, "stdout", stdout)
    verify_worker.main("fake/model")
    replies = [json.loads(x) for x in stdout.getvalue().splitlines()]
    assert "bad input" in replies[0]["error"] and '"keep": true' in replies[1]["raw"]

    # the client side, against a stand-in worker program
    fake = tmp_path / "fakepython"
    fake.write_text("#!/bin/sh\nwhile read line; do echo '{\"raw\": \"{\\\\\"speaker_view\\\\\": \\\\\"quoted\\\\\", \\\\\"verdicts\\\\\": {\\\\\"x\\\\\": {\\\\\"keep\\\\\": false, \\\\\"reason\\\\\": \\\\\"r\\\\\"}}}\"}'; done\n")
    fake.chmod(0o755)
    v = verify.Verifier(Settings(device="cpu", verify_python=str(fake)), "cpu", model_name="qwen3.5-9b")
    assert isinstance(v._backend, verify.WorkerModel) and v.model_name == "Qwen/Qwen3.5-9B"
    assert v.review([{"role": "user", "content": "x"}], ["x"]) == {"speaker_view": "quoted", "verdicts": {"x": {"keep": False, "reason": "r"}}}
    v.close()


def test_compare_models_scores_agreement(tmp_path, capsys):
    import runpy
    mod = runpy.run_path("scripts/compare_models.py")
    con = next(c for c in TAX.categories if c.id == "conspiracy")
    rows = [{"file": "a", "job_id": "j", "segment_id": i, "category": "conspiracy", "label": lab, "text": f"t{i}",
             "passage": [{"text": f"passage {i}"}], "before": [], "after": []}
            for i, lab in enumerate(["false", "false", "correct"])]
    path = tmp_path / "l.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")

    class RejectAll:
        def __init__(self, mid): self.mid = mid
        def generate(self, msgs, n):
            assert con.hypotheses[0] in msgs[1]["content"]
            return '{"speaker_view": "quoted", "verdicts": {"conspiracy": {"keep": false, "reason": "reported view"}}}'
    out = tmp_path / "res.csv"
    assert mod["main"]([str(path), "--models", "qwen2.5-7b", "--out", str(out)], model_factory=RejectAll) == 0
    text = capsys.readouterr().out
    assert "67%" in text and "2/2" in text and "1/1" in text     # 2 of 3 agree, caught 2 false, lost 1 real
    assert out.read_text().count("reported view") == 3


def test_context_goes_into_the_prompt_with_the_identity_rule():
    block = verify.context_block({"genre": "commentary", "speaker_profiles": {"Speaker 1": {"name": "Hamid Mir", "role": "journalist"}}})
    assert "Political commentary" in block and "[Speaker 1] is Hamid Mir, journalist / political analyst" in block
    assert "Never keep or reject a flag because of who the speaker is" in block
    assert verify.context_block({}) is None and verify.context_block({"genre": "auto"}) is None
    msgs = verify.build_prompt([{"text": "x"}], [], [], [{"id": "conspiracy", "label": "C", "description": "d"}], block)
    assert msgs[1]["content"].startswith("About this video:\nType of video: Political commentary")


def test_speaker_and_genre_overrides_are_saved_and_validated():
    import pytest
    rep = analyzer().analyze_text(f"{HATEFUL}. {NEUTRAL}.")
    out = fusion.rescore_report(rep, {"genre": "commentary", "speaker:Speaker 1:name": "  Najam   Sethi ",
                                      "speaker:Speaker 1:role": "journalist"}, TAX.categories, TAX.groups, S)
    assert out["meta"]["genre"] == "commentary"
    assert out["meta"]["speaker_profiles"] == {"Speaker 1": {"name": "Najam Sethi", "role": "journalist"}}
    # scores depend on the words only: context alone changes nothing until the second check runs again
    assert [s["categories"] for s in out["segments"]] == [s["categories"] for s in rep["segments"]]
    cleared = fusion.rescore_report(out, {"speaker:Speaker 1:name": "", "speaker:Speaker 1:role": ""}, TAX.categories, TAX.groups, S)
    assert "speaker_profiles" not in cleared["meta"]
    for bad in ({"genre": "propaganda"}, {"speaker:Speaker 1:role": "saint"}, {"speaker:x:age": "40"}):
        with pytest.raises(ValueError):
            fusion.rescore_report(rep, bad, TAX.categories, TAX.groups, S)


def test_reverify_uses_context_and_replaces_old_verdicts():
    v = FakeVerifier(keep=True, view="own")
    a = analyzer(v)
    rep = a.analyze_text(f"{HATEFUL}. {NEUTRAL}.")
    rep = fusion.rescore_report(rep, {"genre": "commentary", "speaker:Speaker 1:role": "journalist"}, TAX.categories, TAX.groups, S)
    v.keep, v.view, v.calls = False, "quoted", []
    out = a.reverify(rep)
    assert v.calls and "About this video" in v.calls[0][0][1]["content"]
    assert out["meta"]["second_check"]["with_context"] is True and out["meta"]["genre"] == "commentary"
    seg = next(s for s in out["segments"] if "terrorists" in s["text"])
    assert all(x["keep"] is False for x in seg["review"]["verdicts"].values())


def test_reverify_api_runs_in_the_background(tmp_path, monkeypatch):
    import time as _t
    from fastapi.testclient import TestClient
    from app import config
    from app.main import create_app

    monkeypatch.setenv("VSA_DATA_DIR", str(tmp_path / "data"))
    config.get_settings.cache_clear()
    v = FakeVerifier(keep=False)
    client = TestClient(create_app(lambda: analyzer(v)))
    rep = analyzer(FakeVerifier(keep=True)).analyze_text(f"{HATEFUL}. {NEUTRAL}.")
    rep["meta"]["job_id"] = "abcdef123456"
    job = client.post("/api/reverify", json={"report": rep}).json()["job_id"]
    for _ in range(100):
        j = client.get(f"/api/jobs/{job}").json()
        if j["status"] in ("done", "error"):
            break
        _t.sleep(0.05)
    assert j["status"] == "done", j.get("error")
    assert (config.get_settings().results_dir / "abcdef123456.json").exists()      # saved over the original
    assert all(r["id"] != job for r in client.get("/api/jobs").json()["jobs"])      # not listed as a new analysis
    bad = client.post("/api/reverify", json={"report": {"segments": [{"text": "x"}]}})
    assert bad.status_code == 400
    config.get_settings.cache_clear()


def test_customer_view_keeps_names_and_type():
    from app.share import customer_report
    rep = analyzer().analyze_text(f"{HATEFUL}.")
    rep = fusion.rescore_report(rep, {"genre": "interview", "speaker:Speaker 1:name": "Barkha Dutt"}, TAX.categories, TAX.groups, S)
    c = customer_report(rep)
    assert c["meta"]["genre"] == "interview" and c["meta"]["speaker_profiles"]["Speaker 1"]["name"] == "Barkha Dutt"
    from app.pdf_report import build_pdf
    assert build_pdf(rep)[:4] == b"%PDF"
