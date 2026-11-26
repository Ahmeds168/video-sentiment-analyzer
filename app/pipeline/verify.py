"""Second check of flagged passages by an open language model.

The first-stage models judge topics sentence by sentence ("is this text about manipulation?").
They cannot tell describing a view from holding it, or analysing a political deal from
manipulating the listener. This stage shows a language model each flagged passage with the
surrounding transcript (English and the original language) and asks, per flagged category,
whether the passage itself really does what the category describes.

Default model: Qwen2.5-7B-Instruct (Apache-2.0, multilingual) as Unsloth's ready-made 4-bit copy
(unsloth/Qwen2.5-7B-Instruct-bnb-4bit, about 5.5 GB instead of 15 GB to download), so it fits a
Colab T4 next to the other models. PRESETS lists the alternatives Spectra can switch to; newer ones
(Qwen3.5, Gemma 4) need transformers 5 and run in a separate worker process (verify_worker.py). Only flagged passages are checked (at most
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


# Context a reviewer can give about a video. It helps the model read the passage the way it was meant
# (analysis vs endorsement); it must never decide a flag on its own.
GENRES = {
    "auto": ("Not specified", None),
    "commentary": ("Political commentary / news analysis",
                   "Political commentary, a talk show or news analysis. Describing deals, plans, accusations, "
                   "rumours and other people's views is reporting or analysis unless the speaker clearly endorses them."),
    "speech": ("Speech / rally", "A speech, rally or address to an audience. The speaker usually states their own views."),
    "interview": ("Interview", "An interview. Questions often voice a view in order to test it, not to hold it."),
    "debate": ("Debate", "A debate between speakers who disagree. Each speaker may restate the other side's view to rebut it."),
    "sermon": ("Sermon / religious talk", "A sermon or religious talk."),
    "satire": ("Satire / comedy", "Satire or comedy. Exaggeration, irony and mock statements are expected and are not literal claims."),
    "vlog": ("Vlog / personal video", "A vlog or personal video addressed to viewers."),
}
ROLES = {
    "journalist": "journalist / political analyst",
    "anchor": "news anchor / host",
    "politician": "politician",
    "official": "government or security official",
    "religious": "religious speaker",
    "activist": "activist / campaigner",
    "interviewee": "interviewee / member of the public",
    "comedian": "comedian / satirist",
    "other": "other",
}


def context_block(meta: dict | None) -> str | None:
    """The reviewer's description of the video and its speakers, for the second check's prompt."""
    meta = meta or {}
    lines = []
    genre = GENRES.get(meta.get("genre") or "auto", GENRES["auto"])[1]
    if genre:
        lines.append(f"Type of video: {genre}")
    people = []
    for sid, p in sorted((meta.get("speaker_profiles") or {}).items()):
        role = ROLES.get(p.get("role") or "")
        bits = [b for b in (p.get("name"), role) if b]
        if bits:
            people.append(f"- [{sid}] is {', '.join(bits)}")
    if people:
        lines.append("Speakers, as identified by the human reviewer:\n" + "\n".join(people))
    if not lines:
        return None
    return ("\n".join(lines) + "\nUse this only to understand what kind of speech the passage is. Never keep or reject a "
            "flag because of who the speaker is, their job, or how well known or respected they are: judge only "
            "what the passage says.")


def _clip(text: str | None, n: int) -> str:
    text = " ".join(str(text or "").split())
    return text if len(text) <= n else text[: n - 1] + "…"


def build_prompt(passage: list[dict], before: list[dict], after: list[dict],
                 categories: list[dict], context: str | None = None) -> list[dict]:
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
        (f"About this video:\n{context}\n\n" if context else "")
        + f"Transcript before the passage:\n{lines(before, 300)}\n\n"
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
    text = re.sub(r"<think>.*?</think>", "", raw, flags=re.DOTALL)        # reasoning models' scratchpad
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.MULTILINE).strip()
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


# Short names for the models Spectra has been set up to try (VSA_VERIFY_MODEL takes these or any repo id).
PRESETS = {
    "qwen2.5-7b": "unsloth/Qwen2.5-7B-Instruct-bnb-4bit",   # default: ready-made 4-bit, transformers 4
    "qwen3.5-9b": "Qwen/Qwen3.5-9B",                        # newer, needs transformers 5 (run it in a worker)
    "gemma4-e4b": "google/gemma-4-E4B-it",                  # Google, 140+ languages, needs transformers 5
}


def resolve_model(name: str) -> str:
    return PRESETS.get((name or "").strip().lower(), name)


class LocalModel:
    """A chat model loaded in this process. Handles plain text models and the newer
    text-and-image models (Qwen3.5, Gemma 4), which load through a different class."""

    def __init__(self, model_name: str, device: str):
        self.model_name, self.device = model_name, device
        self._tok = self._proc = self._model = None

    def _load(self):
        if self._model is not None:
            return
        import torch
        import transformers as T

        name = self.model_name
        kwargs = {}
        if "bnb-4bit" in name.lower():              # already 4-bit: the repo carries its own settings
            kwargs["device_map"] = "cuda" if self.device == "cuda" else "cpu"
        elif self.device == "cuda":
            # Gemma overflows in float16 on older GPUs such as the T4 (no bfloat16): compute in float32
            compute = torch.float32 if "gemma" in name.lower() else torch.float16
            try:
                kwargs["quantization_config"] = T.BitsAndBytesConfig(
                    load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=compute)
            except Exception:
                kwargs["torch_dtype"] = torch.float16
            kwargs["device_map"] = "cuda"
        try:
            self._tok = T.AutoTokenizer.from_pretrained(name)
        except Exception:
            self._tok = None
        order = ["AutoModelForCausalLM", "AutoModelForImageTextToText", "AutoModelForMultimodalLM"]
        try:   # text-and-image checkpoints (Qwen3.5, Gemma 4) load with their own class, or weights may not match
            archs = T.AutoConfig.from_pretrained(name).architectures or []
            if any("ConditionalGeneration" in a for a in archs):
                order = order[1:] + order[:1]
        except Exception:
            pass
        classes = [getattr(T, c) for c in order if hasattr(T, c)]
        last = None
        for cls in classes:
            try:
                self._model = cls.from_pretrained(name, **kwargs)
                break
            except (ValueError, KeyError, TypeError) as exc:   # not a plain text model: try the multimodal class
                last = exc
        if self._model is None:
            raise last or RuntimeError(f"could not load {name}")
        if self._tok is None or not getattr(self._tok, "chat_template", None):
            self._proc = T.AutoProcessor.from_pretrained(name)
            self._tok = getattr(self._proc, "tokenizer", self._tok)
        self._model.eval()

    def _prompt(self, messages: list[dict]) -> str:
        opts = dict(tokenize=False, add_generation_prompt=True, enable_thinking=False)   # no long reasoning
        try:
            return self._tok.apply_chat_template(messages, **opts)
        except Exception:
            # multimodal chat templates want content as a list of parts
            parts = [{"role": m["role"], "content": [{"type": "text", "text": m["content"]}]} for m in messages]
            return (self._proc or self._tok).apply_chat_template(parts, **opts)

    def generate(self, messages: list[dict], max_new_tokens: int) -> str:
        self._load()
        import torch

        prompt = self._prompt(messages)
        inputs = self._tok(prompt, return_tensors="pt", add_special_tokens=False).to(self._model.device)
        with torch.no_grad():
            out = self._model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                                       pad_token_id=self._tok.pad_token_id or self._tok.eos_token_id)
        return self._tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)

    def close(self):
        self._model = self._tok = self._proc = None
        try:
            import gc
            import torch
            gc.collect()
            torch.cuda.empty_cache()
        except Exception:
            pass


class WorkerModel:
    """The same model, run by another Python (VSA_VERIFY_PYTHON) in its own process.

    Newer models need transformers 5 while the rest of Spectra is pinned to 4; Colab sets up a small
    separate environment for the second check and this talks to it over stdin/stdout."""

    def __init__(self, model_name: str, python: str, hf_home: str | None = None, pythonpath: str | None = None):
        self.model_name, self.python, self.hf_home, self.pythonpath = model_name, python, hf_home, pythonpath
        self._proc = None

    def _start(self):
        if self._proc is not None and self._proc.poll() is None:
            return
        import os
        import subprocess
        from pathlib import Path

        env = dict(os.environ)
        root = Path(__file__).resolve().parents[2]
        if self.hf_home:
            env["HF_HOME"] = self.hf_home
        # newer libraries first, then the app itself
        env["PYTHONPATH"] = os.pathsep.join(p for p in (self.pythonpath, str(root), env.get("PYTHONPATH")) if p)
        self._proc = subprocess.Popen([self.python, "-m", "app.pipeline.verify_worker", self.model_name],
                                      stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, cwd=root, env=env)

    def generate(self, messages: list[dict], max_new_tokens: int) -> str:
        self._start()
        self._proc.stdin.write(json.dumps({"messages": messages, "max_new_tokens": max_new_tokens}) + "\n")
        self._proc.stdin.flush()
        line = self._proc.stdout.readline()
        if not line:
            raise RuntimeError("the second-check worker stopped (see the log above)")
        reply = json.loads(line)
        if reply.get("error"):
            raise RuntimeError(reply["error"])
        return reply.get("raw", "")

    def close(self):
        if self._proc is not None:
            try:
                self._proc.stdin.close()
                self._proc.wait(timeout=30)
            except Exception:
                self._proc.kill()
            self._proc = None


class Verifier:
    """Asks the model about one passage; generation is greedy so results are repeatable."""

    def __init__(self, settings, device: str, model_name: str | None = None):
        self.s = settings
        self.device = device
        self.model_name = resolve_model(model_name or settings.verify_model)
        python = getattr(settings, "verify_python", None)
        pythonpath = getattr(settings, "verify_pythonpath", None)
        if python or pythonpath:
            import sys
            self._backend = WorkerModel(self.model_name, python or sys.executable,
                                        getattr(settings, "verify_hf_home", None), pythonpath)
        else:
            self._backend = LocalModel(self.model_name, device)

    def review(self, messages: list[dict], category_ids: list[str]) -> dict | None:
        try:
            raw = self._backend.generate(messages, min(400, 60 + 60 * len(category_ids)))
            result = parse_response(raw, category_ids)
            if result is None:
                log.warning("verifier reply could not be read: %r", raw[:300])
            return result
        except Exception:
            log.exception("verifier failed")
            return None

    def close(self):
        self._backend.close()


def review_passages(verifier, records: list[dict], segments: list[dict], categories, s,
                    limit: int = 40, progress=None, context: str | None = None) -> tuple[dict[int, dict], int]:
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
                                segments[max(0, lo - 3):lo], segments[hi + 1:hi + 4], cats, context)
        result = verifier.review(messages, [c["id"] for c in cats])
        if result:
            result["model"] = getattr(verifier, "model_name", "reviewer model")
            for i in range(lo, hi + 1):
                reviews[i] = result
    return reviews, len(cands)
