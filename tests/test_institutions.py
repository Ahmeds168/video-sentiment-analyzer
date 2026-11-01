"""Criticism of institutions is informational; violent calls against the state are harm."""
from app.config import load_taxonomy
from app.pipeline import fusion

TAX = load_taxonomy()
S = TAX.scoring
H = {c.id: c.hypotheses[0] for c in TAX.categories if c.hypotheses}


def report_for(lines):
    segs = []
    for i, (text, zs, sig) in enumerate(lines):
        to = {"sentiment": {"negative": 0.7, "neutral": 0.3}, "emotions": {"anger": 0.5, "neutral": 0.5},
              "signals": sig, "zero_shot": zs}
        segs.append(fusion.build_segment({"id": i, "start": i * 5.0, "end": i * 5.0 + 4, "text": text,
                                          "speaker": "Speaker 1"}, to, None, None, TAX.categories, S))
    return fusion.build_report({"duration": len(lines) * 5}, segs, TAX.categories, TAX.groups, S)


def cat(r, cid):
    return next(c for c in r["overall"]["categories"] if c["id"] == cid)


def test_new_categories_exist():
    ids = {c.id for c in TAX.categories}
    assert {"criticism_government", "criticism_military", "criticism_judiciary", "criticism_state",
            "criticism_religious_authorities", "anti_state_violence", "violent_separatism"} <= ids
    groups = {c.id: c.group for c in TAX.categories}
    assert groups["criticism_military"] == "institutions" and groups["anti_state_violence"] == "harm"


def test_criticism_is_reported_but_never_risk():
    r = report_for([
        ("The generals and the establishment have failed this country for decades.",
         {H["criticism_military"]: 0.97, H["criticism_state"]: 0.9}, {"toxicity": 0.1}),
        ("The judges keep protecting the powerful.", {H["criticism_judiciary"]: 0.95}, {"toxicity": 0.05}),
    ])
    o = r["overall"]
    assert cat(r, "criticism_military")["peak"] > S.high and cat(r, "criticism_judiciary")["peak"] > S.high
    assert o["risk_score"] < 20 and not any(f["id"].startswith("criticism_") for f in o["flags"])
    assert "Criticism of institutions (informational, not counted as risk)" in o["summary"]
    assert "military / security agencies" in o["summary"]
    assert [c["id"] for c in o["speakers"][0]["criticises"]][:1] == ["criticism_military"]


def test_violent_calls_against_state_raise_risk():
    r = report_for([("Take up arms and attack the army posts tonight.",
                     {H["anti_state_violence"]: 0.96, H["criticism_military"]: 0.9}, {"threat": 0.8, "toxicity": 0.6})])
    assert cat(r, "anti_state_violence")["severity"] == "high"
    assert r["overall"]["risk_score"] >= 70
    assert any(f["id"] == "anti_state_violence" for f in r["overall"]["flags"])


def test_criticism_without_institution_words_is_reduced():
    plain = report_for([("They have ruined everything for ordinary people.", {H["criticism_military"]: 0.9}, {})])
    named = report_for([("The army has ruined everything for ordinary people.", {H["criticism_military"]: 0.9}, {})])
    assert cat(plain, "criticism_military")["peak"] < cat(named, "criticism_military")["peak"]


def test_defending_is_not_criticising():
    rel = next(c for c in TAX.categories if c.id == "criticism_religious_authorities")
    assert rel.opposite and rel.opposite[0] in fusion.all_hypotheses(TAX.categories)
    ctx = "It's a lie. Shahzad is saying that Mufti Tariq Masood is operating from a taxi. He is lying."
    attack = fusion.score_categories(ctx, {}, {rel.hypotheses[0]: 0.99, rel.opposite[0]: 0.02}, TAX.categories, S)
    defend = fusion.score_categories(ctx, {}, {rel.hypotheses[0]: 0.99, rel.opposite[0]: 0.97}, TAX.categories, S)
    assert attack["criticism_religious_authorities"] > S.high
    assert defend["criticism_religious_authorities"] < S.low
    assert all(c.opposite for c in TAX.categories if c.group == "institutions")
