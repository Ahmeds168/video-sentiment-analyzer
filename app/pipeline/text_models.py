"""Transformer text classifiers.

* Sentiment ........ cardiffnlp/twitter-roberta-base-sentiment-latest (3 classes)
* Emotions ......... SamLowe/roberta-base-go_emotions (28 emotions, multi-label)
* Irony/sarcasm .... cardiffnlp/twitter-roberta-base-irony
* Hate speech ...... facebook/roberta-hate-speech-dynabench-r4-target
* Toxicity ......... Detoxify "unbiased" (toxicity, severe toxicity, obscene,
                     identity attack, insult, threat, sexually explicit)
* Fine categories .. zero-shot NLI (DeBERTa-v3) against the hypotheses in
                     config/categories.yaml - misogyny, antisemitism,
                     Islamophobia, dehumanisation, propaganda, ...
"""
from __future__ import annotations

from typing import Any


def _to_dict(items: Any) -> dict[str, float]:
    if isinstance(items, dict):
        items = [items]
    return {str(x["label"]).lower(): float(x["score"]) for x in items}


class TextAnalyzer:
    def __init__(self, settings, device: str):
        self.s = settings
        self.device = device
        self._pipes: dict[str, Any] = {}
        self._detox = None

    # ------------------------------------------------------------------ utils
    def _pipe(self, key: str, task: str, model: str):
        if key not in self._pipes:
            from transformers import pipeline

            self._pipes[key] = pipeline(task, model=model, device=0 if self.device == "cuda" else -1)
        return self._pipes[key]

    def _classify(self, key: str, model: str, texts: list[str]) -> list[dict[str, float]]:
        if not texts:
            return []
        pipe = self._pipe(key, "text-classification", model)
        out = pipe(texts, top_k=None, truncation=True, max_length=512, batch_size=self.s.batch_size)
        return [_to_dict(o) for o in out]

    # ----------------------------------------------------------------- models
    def sentiment(self, texts: list[str]) -> list[dict[str, float]]:
        res = self._classify("sentiment", self.s.sentiment_model, texts)
        norm = []
        for r in res:  # some checkpoints use LABEL_0/1/2
            norm.append({
                "negative": r.get("negative", r.get("label_0", 0.0)),
                "neutral": r.get("neutral", r.get("label_1", 0.0)),
                "positive": r.get("positive", r.get("label_2", 0.0)),
            })
        return norm

    def emotions(self, texts: list[str]) -> list[dict[str, float]]:
        return self._classify("emotion", self.s.emotion_model, texts)

    def signals(self, texts: list[str]) -> list[dict[str, float]]:
        """Dedicated toxicity / hate / irony classifiers merged into one dict per text."""
        if not texts:
            return []
        out: list[dict[str, float]] = [dict() for _ in texts]

        if self._detox is None:
            from detoxify import Detoxify

            self._detox = Detoxify(self.s.detoxify_variant, device=self.device)
        detox = self._detox.predict(texts)
        for key, values in detox.items():
            if not isinstance(values, (list, tuple)):
                values = [values]
            for i, v in enumerate(values):
                out[i][str(key)] = float(v)

        # Models switched off by the licence profile simply leave their signal out;
        # scoring then falls back to the zero-shot classifier for those categories.
        if self.s.enable_hate_model:
            for i, r in enumerate(self._classify("hate", self.s.hate_model, texts)):
                out[i]["hate"] = r.get("hate", r.get("label_1", 0.0))
        if self.s.enable_irony_model:
            for i, r in enumerate(self._classify("irony", self.s.irony_model, texts)):
                out[i]["irony"] = r.get("irony", r.get("label_1", 0.0))
        return out

    def zero_shot(self, texts: list[str], hypotheses: list[str]) -> list[dict[str, float]]:
        if not texts or not hypotheses:
            return [{} for _ in texts]
        pipe = self._pipe("zero_shot", "zero-shot-classification", self.s.zero_shot_model)
        out = pipe(texts, candidate_labels=hypotheses, hypothesis_template="{}",
                   multi_label=True, batch_size=self.s.batch_size)
        if isinstance(out, dict):
            out = [out]
        return [dict(zip(o["labels"], map(float, o["scores"]))) for o in out]
