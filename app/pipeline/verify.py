"""Second check of flagged passages by an open language model.

The first-stage models judge topics sentence by sentence ("is this text about manipulation?").
They cannot tell describing a view from holding it, or analysing a political deal from
manipulating the listener. This stage shows a language model each flagged passage with the
surrounding transcript (English and the original language) and asks, per flagged category,
whether the passage itself really does what the category describes.

Default model: Qwen2.5-7B-Instruct (Apache-2.0, multilingual) as Unsloth's ready-made 4-bit copy
(unsloth/Qwen2.5-7B-Instruct-bnb-4bit, about 5.5 GB instead of 15 GB to download), so it fits a
Colab T4 next to the other models. Only flagged passages are checked (at most
VSA_VERIFY_MAX per video), so a 10-minute video adds a few minutes at most.
"""
from __future__ import annotations

import json
import logging
import re

log = logging.getLogger(__name__)

SYSTEM = (
    "You review automatic content-moderation flags on transcripts of spoken video. The transcripts are "
    "often Urdu, Punjabi or Hindi speech machine-translated into English, so the translation can lose "
    "who said what; check the original text when it is given.\n"
    "The automatic models flag sentences by topic. Your job is to judge what the speaker is actually "
    "doing in the passage. Be fair and precise:\n"
    "- Describing, quoting, reporting, summarising or analysing someone else's view is not holding it.\n"
    "- Criticising a government, party, politician, army or other institution is political criticism, "
    "not hate speech and not a conspiracy theory, unless it claims a secret group covertly controls events.\n"
    "- Analysing or predicting political deals, strategy or negotiations is not manipulating the listener.\n"
    "- Strong opinions, anger or sarcasm alone do not make a passage hateful or manipulative.\n"
    "Keep a flag only if the passage itself clearly does what the category describes. "
    "Answer with one JSON object and nothing else."
)


def _clip(text: str | None, n: int) -> str:
    text = " ".join(str(text or "").split())
    return text if len(text) <= n else text[: n - 1] + "…"


def build_prompt(passage: list[dict], before: list[dict], after: list[dict],
                 categories: list[dict]) -> list[dict]:
    """passage / before / after: transcript segments {text, original_text?, speaker?}.
    categories: [{id, label, description}] flagged in the passage."""
    def lines(segs, n):
        out = []
        for s in segs:
            who = f"[{s['speaker']}] " if s.get("speaker") else ""
            out.append(f"{who}{_clip(s.get('text'), n)}")
            if s.get("original_text"):
                out.append(f"    (original: {_clip(s['original_text'], n)})")
        return "\n".join(out) or "(none)"

    cats = "\n".join(f'- "{c["id"]}": {c["label"]}. Flag means: {c["description"]}' for c in categories)
    example = ", ".join(f'"{c["id"]}": {{"keep": true or false, "reason": "..."}}' for c in categories)
    user = (
        f"Transcript before the passage:\n{lines(before, 300)}\n\n"
        f"PASSAGE TO CHECK:\n{lines(passage, 700)}\n\n"
        f"Transcript after the passage:\n{lines(after, 300)}\n\n"
        f"The passage was automatically flagged for:\n{cats}\n\n"
        "1. speaker_view: is the speaker of the passage stating their own view (\"own\"), quoting, reporting "
        "or describing someone else's view (\"quoted\"), or is it unclear (\"unclear\")?\n"
        "2. For each flagged category: keep the flag (true) or reject it as a false flag (false), with a "
        "reason of at most 20 words.\n\n"
        f'Reply exactly in this form: {{"speaker_view": "own" or "quoted" or "unclear", "verdicts": {{{example}}}}}'
    )
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]


def parse_response(raw: str, category_ids: list[str]) -> dict | None:
    """Pull the JSON verdict out of the model's reply; None if it can't be read."""
    if not raw:
        return None
    text = re.sub(r"^```(?:json)?|```$", "", raw.strip(), flags=re.MULTILINE).strip()
    start = text.find("{")
    if start < 0:
        return None
    data = None
    depth = 0
    for i in range(start, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                try:
                    data = json.loads(text[start:i + 1])
                except json.JSONDecodeError:
                    return None
                break
    if not isinstance(data, dict):
        return None
    view = str(data.get("speaker_view", "unclear")).lower()
    verdicts = {}
    for cid, v in (data.get("verdicts") or {}).items():
        if cid not in category_ids or not isinstance(v, dict):
            continue
        keep = v.get("keep")
        if isinstance(keep, str):
            keep = keep.strip().lower() in ("true", "yes", "keep")
        if not isinstance(keep, bool):
            continue
        verdicts[cid] = {"keep": keep, "reason": _clip(v.get("reason"), 200)}
    if not verdicts:
        return None
    return {"speaker_view": view if view in ("own", "quoted", "unclear") else "unclear", "verdicts": verdicts}


class Verifier:
    """Loads the language model on first use; generation is greedy so results are repeatable."""

    def __init__(self, settings, device: str):
        self.s = settings
        self.device = device
        self.model_name = settings.verify_model
        self._tok = None
        self._model = None

    def _load(self):
        if self._model is not None:
            return
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        kwargs = {}
        if "bnb-4bit" in self.model_name.lower():     # already 4-bit: the repo carries its own settings
            kwargs["device_map"] = "cuda" if self.device == "cuda" else "cpu"
        elif self.device == "cuda":
            try:
                from transformers import BitsAndBytesConfig

                kwargs["quantization_config"] = BitsAndBytesConfig(
                    load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16)
                kwargs["device_map"] = "cuda"
            except Exception:  # bitsandbytes missing: half precision still fits on larger GPUs
                kwargs.update(torch_dtype=torch.float16, device_map="cuda")
        self._tok = AutoTokenizer.from_pretrained(self.model_name)
        self._model = AutoModelForCausalLM.from_pretrained(self.model_name, **kwargs)
        self._model.eval()

    def review(self, messages: list[dict], category_ids: list[str]) -> dict | None:
        try:
            self._load()
            import torch

            prompt = self._tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = self._tok(prompt, return_tensors="pt").to(self._model.device)
            with torch.no_grad():
                out = self._model.generate(**inputs, max_new_tokens=min(400, 60 + 60 * len(category_ids)),
                                           do_sample=False, pad_token_id=self._tok.eos_token_id)
            raw = self._tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
            result = parse_response(raw, category_ids)
            if result is None:
                log.warning("verifier reply could not be read: %r", raw[:300])
            return result
        except Exception:
            log.exception("verifier failed")
            return None


def review_passages(verifier, records: list[dict], segments: list[dict], categories, s,
                    limit: int = 40, progress=None) -> tuple[dict[int, dict], int]:
    """Run the second check. Returns ({segment index: review}, passages checked).

    records: first-pass segment records (with category scores and windows);
    segments: the transcript segments in the same order ({text, original_text, speaker})."""
    from . import fusion

    by_id = {c.id: c for c in categories}
    cands = fusion.verify_candidates(records, categories, s, limit)
    reviews: dict[int, dict] = {}
    for n, cand in enumerate(cands):
        if progress:
            progress(n / max(1, len(cands)), f"Second check of flagged passages · {n + 1} of {len(cands)}")
        idx = cand["indexes"]
        lo, hi = min(idx), max(idx)
        cats = [{"id": cid, "label": by_id[cid].label,
                 "description": by_id[cid].hypotheses[0] if by_id[cid].hypotheses else by_id[cid].label}
                for cid in cand["categories"] if cid in by_id]
        if not cats:
            continue
        messages = build_prompt([segments[i] for i in range(lo, hi + 1)],
                                segments[max(0, lo - 3):lo], segments[hi + 1:hi + 4], cats)
        result = verifier.review(messages, [c["id"] for c in cats])
        if result:
            result["model"] = getattr(verifier, "model_name", "reviewer model")
            for i in range(lo, hi + 1):
                reviews[i] = result
    return reviews, len(cands)
