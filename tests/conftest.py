import pytest


@pytest.fixture(autouse=True)
def _no_real_clip(monkeypatch):
    """Analyzers built without an explicit visual_content get a neutral stand-in, not real CLIP."""
    from app.pipeline import visual_content
    from tests.fakes import FakeVisualContent

    monkeypatch.setattr(visual_content, "VisualContentAnalyzer", FakeVisualContent)
