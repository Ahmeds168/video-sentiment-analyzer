from app.pipeline import transcribe as t


def test_prompt_only_for_urdu_and_punjabi(monkeypatch):
    monkeypatch.delenv("VSA_TERM_PROMPT", raising=False)
    assert t.term_prompt("ur") == t.TERM_PROMPT and t.term_prompt("pa")
    assert t.term_prompt("hi") is None and t.term_prompt("en") is None and t.term_prompt(None) is None


def test_prompt_can_be_off_or_custom(monkeypatch):
    monkeypatch.setenv("VSA_TERM_PROMPT", "off")
    assert t.term_prompt("ur") is None
    monkeypatch.setenv("VSA_TERM_PROMPT", "کسٹم")
    assert t.term_prompt("ur") == "کسٹم"
